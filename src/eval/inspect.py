"""Inspect the evidence behind a reported score.

  python -m eval.inspect --benchmark afrimmlu --model afirka-sft
  python -m eval.inspect --benchmark flores200_en2x --model afirka-sft --language zul --n 3
  python -m eval.inspect --benchmark afrimmlu --model afirka-sft --wrong --language xho
  python -m eval.inspect --benchmark afrimmlu --model afirka-sft --id xho-test-0042

With no filter it prints the run's `samples.md` (3-5 examples picked to be read). With a filter it
draws from the full per-example predictions, if they were saved.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone

from eval.results import (
    DEFAULT_RESULTS,
    model_dir,
    read_json,
    read_jsonl,
    render_example,
    resolve_run,
    select_samples,
    stdout_safe,
)


def _stale(run: dict) -> bool:
    if run.get("status") != "running" or not run.get("heartbeat_utc"):
        return False
    beat = datetime.strptime(run["heartbeat_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - beat > timedelta(hours=1)


def header(root: str, run_id: str, model: str, bench: str) -> str:
    mdir = model_dir(root, run_id, model)
    run = read_json(mdir / "run.json")
    m = read_json(mdir / bench / "metrics.json")
    prim = m["overall"]["primary"]
    lines = [f"run {run_id} | model {model} | benchmark {bench} ({m['benchmark_version']})",
             f"run status: {run['status']}" + ("  (STALE: no heartbeat for over an hour, probably crashed)"
                                                if _stale(run) else "")
             + f" | benchmark status: {m['status']} | prompt mode: {m.get('model_prompt_mode')}"]
    if run.get("synthetic"):
        lines.append("*** SYNTHETIC: produced by the mock model, scores are meaningless ***")
    langs = m["per_language"]
    counts = {s: sum(v["status"] == s for v in langs.values()) for s in ("ok", "failed", "unsupported")}
    lines.append(f"{m['primary_metric']} (macro-average over {counts['ok']} languages): "
                 + (f"{prim:.2f}" if prim is not None else "n/a")
                 + f" | languages ok={counts['ok']} failed={counts['failed']} unsupported={counts['unsupported']}")
    for lang, v in langs.items():
        if v["status"] == "failed":
            lines.append(f"  FAILED {lang}: {v.get('error')}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m eval.inspect", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--run", default=None, help="run id (default: latest run with this model+benchmark)")
    p.add_argument("--language")
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--correct", action="store_true", help="only correct predictions")
    p.add_argument("--wrong", action="store_true", help="only incorrect predictions")
    p.add_argument("--warnings", action="store_true", help="only examples with parsing/evaluation warnings")
    p.add_argument("--id", help="show one example by id")
    p.add_argument("--samples", action="store_true", help="print samples.md as written at run time")
    p.add_argument("--prompt-chars", type=int, default=3000, help="clip long prompts (0 = never)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results-dir", default=DEFAULT_RESULTS)
    a = p.parse_args(argv)
    stdout_safe()

    try:
        run_id = resolve_run(a.results_dir, a.model, a.benchmark, a.run)
        bdir = model_dir(a.results_dir, run_id, a.model) / a.benchmark
        print(header(a.results_dir, run_id, a.model, a.benchmark))
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    print()

    filtered = any([a.language, a.correct, a.wrong, a.warnings, a.id])
    samples = bdir / "samples.md"
    if not filtered and samples.exists() or a.samples:
        print(samples.read_text(encoding="utf-8") if samples.exists() else "no samples.md for this run")
        return 0 if samples.exists() else 1

    pred_dir = bdir / "predictions"
    files = [pred_dir / f"{a.language}.jsonl"] if a.language else sorted(pred_dir.glob("*.jsonl"))
    files = [f for f in files if f.exists()]
    if not files:
        print("no saved predictions for this selection (run without --no-predictions to keep them); "
              "use --samples for the report written at run time", file=sys.stderr)
        return 1
    records = [r for f in files for r in read_jsonl(f)]
    if a.id:
        records = [r for r in records if r["id"] == a.id]
    if a.correct:
        records = [r for r in records if r["correct"]]
    if a.wrong:
        records = [r for r in records if r["correct"] is False]
    if a.warnings:
        records = [r for r in records if r["warnings"]]
    if not records:
        print("no examples match", file=sys.stderr)
        return 1
    proto = read_json(bdir / "metrics.json").get("protocol")
    chosen = records if a.id else select_samples(records, a.n, a.seed)
    print(f"showing {len(chosen)} of {len(records)} matching examples\n")
    for i, r in enumerate(chosen, 1):
        print(render_example(r, proto, a.prompt_chars, index=i))
    return 0


if __name__ == "__main__":
    sys.exit(main())
