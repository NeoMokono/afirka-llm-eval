"""Evaluation runner.

  python -m eval.runner --model afirka-sft --benchmarks afrimmlu --languages zul xho --limit 50
  python -m eval.runner --model gemma-4-e2b-it --language-set full-coverage-14

Coordinates model and benchmark adapters and writes results. One unit of work is a
(model, benchmark, language); a failed unit is recorded and the run continues, so one gated
dataset or one out-of-memory language never discards the rest.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import yaml

from eval import __version__
from eval.benchmarks import (
    BENCHMARK_NAMES,
    Benchmark,
    UnsupportedLanguage,
    get_benchmark,
    load_benchmarks_config,
)
from eval.metrics import metric_signatures
from eval.models import ModelAdapter, library_versions, load_model, load_models_config
from eval.results import (
    DEFAULT_RESULTS,
    aggregate,
    atomic_write_json,
    git_info,
    model_dir,
    read_json,
    read_jsonl,
    render_samples,
    utc_now,
    write_jsonl,
)


def evaluate_unit(bench: Benchmark, model: ModelAdapter, language: str, limit: int | None
                  ) -> list[dict[str, Any]]:
    """Run one language of one benchmark; return per-example records (not yet run-stamped)."""
    examples = bench.load(language, limit)
    reqs = [bench.request(ex) for ex in examples]
    if bench.kind == "choice":
        resps = model.score_choices([r.prompt for r in reqs], [r.choices for r in reqs])
    else:
        resps = [None] * len(reqs)
        by_setting: dict[tuple, list[int]] = {}
        for i, r in enumerate(reqs):
            by_setting.setdefault((r.max_new_tokens, r.stop), []).append(i)
        for (max_new, stop), idx in by_setting.items():
            for i, g in zip(idx, model.generate([reqs[i].prompt for i in idx], max_new, stop),
                            strict=True):
                resps[i] = g
    records = []
    for ex, req, resp in zip(examples, reqs, resps, strict=True):
        s = bench.score(ex, req, resp)
        s["warnings"] = [*s["warnings"], *getattr(resp, "notes", [])]
        records.append({
            "id": ex.id, "language": ex.language, "group": ex.group, "template_id": bench.template_id,
            "rendered_prompt": resp.rendered_prompt, "inputs": ex.inputs, "reference": ex.reference,
            "raw_output": s["raw_output"], "prediction": s["prediction"], "correct": s["correct"],
            "value": s["value"], "note": s["note"], "warnings": s["warnings"], "detail": s["detail"],
        })
    return records


def _stamp(records: list[dict[str, Any]], bench: Benchmark, run_id: str, model_id: str) -> None:
    for r in records:
        r["benchmark"], r["benchmark_version"] = bench.name, bench.version
        r["run_id"], r["model_id"] = run_id, model_id


def _parse_shots(tokens: list[str] | None) -> tuple[int | None, dict[str, int]]:
    default, per = None, {}
    for t in tokens or []:
        if "=" in t:
            k, v = t.split("=", 1)
            per[k] = int(v)
        else:
            default = int(t)
    return default, per


def run_model(model_name: str, model_spec: dict[str, Any], args: argparse.Namespace,
              bench_cfg: dict[str, Any]) -> int:
    run_dir = model_dir(args.results_dir, args.run_id, model_name)
    run_json = run_dir / "run.json"
    if run_json.exists() and not args.resume:
        print(f"{run_dir} already exists; use --resume to continue it or choose another --run-id",
              file=sys.stderr)
        return 2
    prior = read_json(run_json) if run_json.exists() else None

    shots_default, shots_per = _parse_shots(args.shots)
    meta: dict[str, Any] = {
        "run_id": args.run_id, "model_id": model_name, "status": "running", "synthetic": False,
        "started_utc": prior["started_utc"] if prior else utc_now(), "finished_utc": None,
        "heartbeat_utc": utc_now(), "command": "python -m eval.runner " + " ".join(sys.argv[1:]), "eval_version": __version__,
        "git": git_info(), "metric_signatures": metric_signatures(),
        "settings": {"benchmarks": args.benchmarks, "languages": args.languages,
                     "language_set": args.language_set, "limit": args.limit,
                     "shots": args.shots, "seed": args.seed,
                     "save_predictions": not args.no_predictions,
                     "decoding": "greedy (no sampling); choice tasks are scored, not generated",
                     "data_root": args.data_root},
        "libraries": library_versions(), "benchmarks": dict(prior["benchmarks"]) if prior else {},
        "error": None,
    }
    if prior:  # a resume may add benchmarks: keep the full list of what this run id covers
        meta["settings"]["benchmarks"] = sorted({*prior["settings"]["benchmarks"], *args.benchmarks})
    atomic_write_json(run_json, meta)

    try:
        print(f"[{model_name}] loading model ...", flush=True)
        model = load_model(model_name, model_spec)
        meta["model"] = model.metadata()
        meta["synthetic"] = bool(model.synthetic)
    except Exception as exc:  # noqa: BLE001 - recorded, run is marked failed
        meta.update(status="failed", finished_utc=utc_now(), error=f"model load failed: {exc!r}")
        atomic_write_json(run_json, meta)
        print(f"[{model_name}] FAILED to load: {exc!r}", file=sys.stderr)
        return 1
    atomic_write_json(run_json, meta)

    any_failed = False
    try:
        for bname in args.benchmarks:
            any_failed |= not _run_benchmark(bname, model, meta, run_dir, args, bench_cfg,
                                             shots_default, shots_per)
    except KeyboardInterrupt:
        meta.update(status="interrupted", finished_utc=utc_now())
        atomic_write_json(run_json, meta)
        print(f"\n[{model_name}] interrupted; finished units are kept, rerun with --resume", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        meta.update(status="failed", finished_utc=utc_now(), error="".join(traceback.format_exception_only(exc)).strip())
        atomic_write_json(run_json, meta)
        raise
    meta.update(status="partial" if any_failed else "complete", finished_utc=utc_now())
    atomic_write_json(run_json, meta)
    print(f"[{model_name}] {meta['status']} -> {run_dir}")
    return 1 if any_failed else 0


def _run_benchmark(bname: str, model: ModelAdapter, meta: dict[str, Any], run_dir: Path,
                   args: argparse.Namespace, bench_cfg: dict[str, Any],
                   shots_default: int | None, shots_per: dict[str, int]) -> bool:
    bdir = run_dir / bname
    mfile = bdir / "metrics.json"
    try:
        bench = get_benchmark(bname, bench_cfg, args.data_root,
                              shots_per.get(bname, shots_default), args.seed)
    except Exception as exc:  # noqa: BLE001 - bad config/shots: record and move on
        meta["benchmarks"][bname] = {"status": "failed", "error": repr(exc)}
        atomic_write_json(run_dir / "run.json", meta)
        print(f"[{bname}] cannot start: {exc!r}", file=sys.stderr)
        return False

    langs = list(bench.languages) if args.languages == ["all"] else args.languages
    protocol_hash = bench.protocol_hash()
    metrics: dict[str, Any]
    if mfile.exists():
        metrics = read_json(mfile)
        if metrics["config_hash"] != protocol_hash or metrics.get("limit") != args.limit:
            meta["benchmarks"][bname] = {"status": "failed", "error": "resume with different settings"}
            print(f"[{bname}] existing results use different settings (config_hash/limit); "
                  "start a new --run-id", file=sys.stderr)
            return False
    else:
        metrics = {
            "benchmark": bname, "benchmark_version": bench.version, "run_id": args.run_id,
            "model_id": meta["model_id"], "synthetic": meta["synthetic"], "status": "running",
            "primary_metric": bench.primary, "higher_is_better": True, "scale": "0-100",
            "limit": args.limit, "protocol": bench.protocol(), "config_hash": protocol_hash,
            "dataset": {"id": bench.cfg["dataset"], "revision": bench.cfg.get("revision"),
                        "source": "local data root" if args.data_root else "huggingface hub",
                        "license": bench.cfg.get("license")},
            "model_prompt_mode": meta["model"].get("prompt_mode"),
            "per_language": {}, "overall": {},
        }
    pred_dir = bdir / "predictions"
    ok = True
    for lang in langs:
        prev = metrics["per_language"].get(lang)
        if prev and prev["status"] in ("ok", "unsupported"):
            continue
        t0 = time.time()
        try:
            records = evaluate_unit(bench, model, lang, args.limit)
            _stamp(records, bench, args.run_id, meta["model_id"])
            summary = bench.summarize(records)
            summary.update(status="ok", seconds=round(time.time() - t0, 1))
            if not args.no_predictions:
                write_jsonl(pred_dir / f"{lang}.jsonl", records)
            print(f"[{bname}] {lang}: n={summary['n']} {bench.primary}={summary['primary']:.2f} "
                  f"({summary['seconds']}s)", flush=True)
        except UnsupportedLanguage as exc:
            summary, records = {"status": "unsupported", "error": str(exc)}, []
            print(f"[{bname}] {lang}: unsupported (not in this benchmark)", flush=True)
        except Exception as exc:  # noqa: BLE001 - one bad unit must not stop the run
            summary, records, ok = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}, [], False
            print(f"[{bname}] {lang}: FAILED {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            if "OutOfMemory" in type(exc).__name__:
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
        metrics["per_language"][lang] = summary
        metrics["overall"] = aggregate(metrics["per_language"])
        metrics["updated_utc"] = utc_now()
        atomic_write_json(mfile, metrics)
        meta["heartbeat_utc"] = utc_now()
        atomic_write_json(run_dir / "run.json", meta)

    statuses = {v["status"] for v in metrics["per_language"].values()}
    metrics["status"] = "complete" if "failed" not in statuses else "partial"
    metrics["overall"] = aggregate(metrics["per_language"])
    atomic_write_json(mfile, metrics)
    # sample report from saved predictions (covers resumed runs) or this session's records
    all_records = []
    for f in sorted(pred_dir.glob("*.jsonl")) if pred_dir.exists() else []:
        all_records += read_jsonl(f)
    if all_records:
        (bdir / "samples.md").write_text(render_samples(all_records, metrics, args.samples), encoding="utf-8")
    meta["benchmarks"][bname] = {
        "status": metrics["status"],
        "languages": {k: v["status"] for k, v in metrics["per_language"].items()},
    }
    atomic_write_json(run_dir / "run.json", meta)
    return ok


def load_language_sets(path: str | Path) -> dict[str, list[str]]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["language_sets"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m eval.runner", description=__doc__.split("\n\n")[1] if __doc__ else "")
    p.add_argument("--model", nargs="+", required=True, help="model names from the models config")
    p.add_argument("--benchmarks", nargs="+", default=["all"],
                   help=f"benchmark names or 'all' ({', '.join(BENCHMARK_NAMES)})")
    p.add_argument("--languages", nargs="+", default=["all"],
                   help="language codes, or 'all' (every language each benchmark ships)")
    p.add_argument("--language-set", default=None,
                   help="named language list from --language-sets-config, instead of --languages")
    p.add_argument("--language-sets-config", default="configs/language_sets.yaml")
    p.add_argument("--limit", type=int, default=None, help="seeded random subset per language (debug/smoke)")
    p.add_argument("--shots", nargs="+", default=None, metavar="N|BENCH=N",
                   help="override few-shot count: one integer for all, and/or BENCH=N pairs")
    p.add_argument("--seed", type=int, default=0, help="seed for few-shot and --limit selection")
    p.add_argument("--run-id", default=None, help="default: UTC timestamp")
    p.add_argument("--resume", action="store_true", help="continue an existing run id, skipping finished languages")
    p.add_argument("--no-predictions", action="store_true", help="do not save per-example JSONL")
    p.add_argument("--samples", type=int, default=5, help="examples in each samples.md")
    p.add_argument("--results-dir", default=DEFAULT_RESULTS)
    p.add_argument("--models-config", default="configs/models.yaml")
    p.add_argument("--benchmarks-config", default="configs/benchmarks.yaml")
    p.add_argument("--data-root", default=None, help="local dataset mirror (offline); default: Hugging Face Hub")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.run_id = args.run_id or time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    if args.language_set:
        if args.languages != ["all"]:
            print("give --languages or --language-set, not both", file=sys.stderr)
            return 2
        sets = load_language_sets(args.language_sets_config)
        if args.language_set not in sets:
            print(f"unknown language set {args.language_set!r}; known: {', '.join(sets)}", file=sys.stderr)
            return 2
        args.languages = list(sets[args.language_set])
    bench_cfg = load_benchmarks_config(args.benchmarks_config)
    args.benchmarks = BENCHMARK_NAMES if args.benchmarks == ["all"] else args.benchmarks
    unknown = [b for b in args.benchmarks if b not in bench_cfg or b not in BENCHMARK_NAMES]
    if unknown:
        print(f"unknown benchmark(s): {unknown}", file=sys.stderr)
        return 2
    models = load_models_config(args.models_config)
    missing = [m for m in args.model if m not in models]
    if missing:
        print(f"model(s) not in {args.models_config}: {missing}", file=sys.stderr)
        return 2
    code = 0
    for name in args.model:
        code = max(code, run_model(name, models[name], args, bench_cfg))
    print(f"run id: {args.run_id}")
    return code


if __name__ == "__main__":
    sys.exit(main())
