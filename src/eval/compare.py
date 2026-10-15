"""Compare a baseline with one or more candidates, and show benchmark coverage.

  python -m eval.compare --baseline gemma-4-e2b-it --candidate afirka-sft
  python -m eval.compare --run 20261015 --baseline gemma-4-e2b-it --candidate afirka-sft --by-language
  python -m eval.compare --baseline runA/base --candidate runB/sft --benchmarks afrimmlu belebele
  python -m eval.compare --coverage [--run RUN]

Conventions
  * Every metric is 0-100 and higher is better, so a POSITIVE change always means the candidate
    improved: delta = candidate - baseline; relative change = delta / baseline (shown as n/a when
    the baseline is 0, because the ratio is then meaningless).
  * "Overall" is the macro-average over the languages that are `ok` for BOTH models, so a
    language that failed for one model cannot silently change the comparison.
  * There is no single score across benchmarks.
  * Confidence intervals and p-values are paired over examples (same ids for both models) and
    describe test-set sampling noise only, not training-run variance: with a single SFT run
    per condition, a difference larger than the CI can still be seed luck. Per-language p-values
    are Holm-adjusted within each benchmark; a verdict arrow needs the adjusted p < 0.05.
  * The interval is for the headline metric itself (corpus chrF++, pooled slot F1, or the mean for
    accuracy-type scores), obtained by resampling examples and recomputing it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from eval.metrics import (
    chrf_from_stats,
    chrf_sentence_stats,
    f1_from_counts,
    mcnemar_exact,
    mean_score,
    paired_bootstrap_stats,
    relative_change,
)
from eval.results import (
    DEFAULT_RESULTS,
    model_dir,
    read_json,
    read_jsonl,
    resolve_run,
    stdout_safe,
)

PROTOCOL_KEYS = ("dataset", "revision", "eval_split", "template_id", "instruction", "scoring",
                 "shots", "fewshot_split", "seed", "max_new_tokens", "primary_metric")


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values for a family of tests."""
    order = sorted(pvals, key=pvals.get)
    m, adj, running = len(order), {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    return adj


def num(x: float | None, signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:+.1f}" if signed else f"{x:.1f}"


class Side:
    """One model in one run, loaded lazily."""

    def __init__(self, root: str, ref: str, default_run: str | None):
        self.root = root
        if "/" in ref:
            self.run, self.model = ref.split("/", 1)
        else:
            self.model, self.run = ref, default_run  # type: ignore[assignment]
        self.dir: Path | None = None

    def resolve(self, bench: str | None = None) -> None:
        self.run = resolve_run(self.root, self.model, bench, self.run)
        self.dir = model_dir(self.root, self.run, self.model)

    @property
    def label(self) -> str:
        return f"{self.run}/{self.model}"

    def run_json(self) -> dict[str, Any]:
        return read_json(self.dir / "run.json")  # type: ignore[operator]

    def metrics(self, bench: str) -> dict[str, Any] | None:
        f = self.dir / bench / "metrics.json"  # type: ignore[operator]
        return read_json(f) if f.exists() else None

    def records(self, bench: str, lang: str) -> list[dict[str, Any]] | None:
        f = self.dir / bench / "predictions" / f"{lang}.jsonl"  # type: ignore[operator]
        return read_jsonl(f) if f.exists() else None


def stat_spec(bench: str):
    """(rows-from-records, score) for the benchmark's *headline* metric. The bootstrap resamples
    these sufficient statistics and recomputes the headline score, so the interval is for the
    number in the table: corpus chrF++ for translation, pooled-count F1 for slots, and a plain
    mean otherwise."""
    if bench.startswith("flores200"):
        return (lambda recs: np.array([chrf_sentence_stats(r["prediction"], r["reference"]) for r in recs]),
                chrf_from_stats)
    if bench == "injongo_slots":
        return (lambda recs: np.array([[r["detail"]["tp"], r["detail"]["fp"], r["detail"]["fn"]]
                                       for r in recs], dtype=float),
                lambda s: f1_from_counts(*s))
    return (lambda recs: np.array([[r["value"], 1.0] for r in recs]), mean_score)


def protocol_diff(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    pa, pb = a.get("protocol", {}), b.get("protocol", {})
    return [f"{k}: {pa.get(k)!r} vs {pb.get(k)!r}" for k in PROTOCOL_KEYS if pa.get(k) != pb.get(k)]


def paired(base: Side, cand: Side, bench: str, lang: str) -> dict[str, Any] | None:
    """Paired statistics for one language, or None if they cannot be computed soundly: missing
    predictions, or example ids that are not unique (pairing would then be wrong)."""
    ra, rb = base.records(bench, lang), cand.records(bench, lang)
    if ra is None or rb is None:
        return None
    ia, ib = {r["id"]: r for r in ra}, {r["id"]: r for r in rb}
    if len(ia) != len(ra) or len(ib) != len(rb):
        return None
    ids = sorted(set(ia) & set(ib))
    if not ids:
        return None
    rows, score = stat_spec(bench)
    A, B = rows([ia[i] for i in ids]), rows([ib[i] for i in ids])
    stats = paired_bootstrap_stats({lang: (A, B)}, score, n_boot=2000, seed=0)
    out: dict[str, Any] = {"A": A, "B": B, "score": score, "n_paired": len(ids),
                           "n_unpaired": len(set(ia) ^ set(ib)),
                           "ci": (stats["ci_low"], stats["ci_high"]), "p": stats["p_boot"],
                           "test": "bootstrap"}
    # McNemar only when the per-example value really is right/wrong (0 or 100). Where it is a
    # graded score (sentence chrF++, slot F1) the test must match the interval above: bootstrap.
    binary = all(ia[i]["correct"] is not None and ib[i]["correct"] is not None
                 and ia[i]["value"] == 100.0 * ia[i]["correct"]
                 and ib[i]["value"] == 100.0 * ib[i]["correct"] for i in ids)
    if binary:
        mc = mcnemar_exact([bool(ia[i]["correct"]) for i in ids], [bool(ib[i]["correct"]) for i in ids])
        out.update(p=mc["p"], test="McNemar exact")
    return out


def compare_benchmark(base: Side, cand: Side, bench: str, by_language: bool) -> tuple[list[str], list[str]]:
    """-> (overall table row cells, markdown lines for the per-language section)"""
    mb, mc = base.metrics(bench), cand.metrics(bench)
    notes: list[str] = []
    if mb is None or mc is None:
        missing = [s.label for s, m in ((base, mb), (cand, mc)) if m is None]
        return [bench, "-", "-", "-", "-", "-", "-", "-", f"no results for {', '.join(missing)}"], []
    diff = protocol_diff(mb, mc)
    if diff:
        notes.append("PROTOCOL DIFFERS: " + "; ".join(diff))
    if mb.get("limit") != mc.get("limit"):
        notes.append(f"limit differs ({mb.get('limit')} vs {mc.get('limit')})")
    if mb["status"] != "complete" or mc["status"] != "complete":
        notes.append(f"status {mb['status']}/{mc['status']}")
    if mb.get("model_prompt_mode") != mc.get("model_prompt_mode"):
        notes.append(f"prompt mode {mb.get('model_prompt_mode')} vs {mc.get('model_prompt_mode')}")

    langs = sorted(set(mb["per_language"]) | set(mc["per_language"]))
    rows, shared, pvals, per = [], [], {}, {}
    for lang in langs:
        sa, sb = mb["per_language"].get(lang), mc["per_language"].get(lang)
        st = [(s or {}).get("status", "missing") for s in (sa, sb)]
        if st != ["ok", "ok"]:
            rows.append([lang, "-", *(num(s["primary"]) if s and s.get("status") == "ok" else st[i]
                                       for i, s in enumerate((sa, sb))), "-", "-", "-", "-", "-"])
            continue
        shared.append(lang)
        d = sb["primary"] - sa["primary"]
        pr = paired(base, cand, bench, lang)
        per[lang] = pr
        if pr:
            pvals[lang] = pr["p"]
        rows.append([lang, str(sb["n"]), num(sa["primary"]), num(sb["primary"]), num(d, True),
                     (num(relative_change(sa["primary"], sb["primary"]), True) + "%")
                     if relative_change(sa["primary"], sb["primary"]) is not None else "n/a",
                     "", "", ""])
    adj = holm(pvals) if pvals else {}
    for row in rows:
        lang = row[0]
        if lang in per and per[lang]:
            pr = per[lang]
            row[6] = f"[{pr['ci'][0]:+.1f}, {pr['ci'][1]:+.1f}]"
            row[7] = f"{pr['p']:.3g} ({adj[lang]:.3g})"
            d = float(row[4])
            row[8] = ("↑" if d > 0 else "↓") if adj[lang] < 0.05 else "~"

    if not shared:
        return [bench, "-", "-", "-", "-", "-", "-", "-", "no language ok for both models"], []
    a_over = float(np.mean([mb["per_language"][g]["primary"] for g in shared]))
    b_over = float(np.mean([mc["per_language"][g]["primary"] for g in shared]))
    ci = ""
    if all(per.get(g) for g in shared):
        st = paired_bootstrap_stats({g: (per[g]["A"], per[g]["B"]) for g in shared},
                                    per[shared[0]]["score"], n_boot=2000, seed=0)
        ci = f"[{st['ci_low']:+.1f}, {st['ci_high']:+.1f}]"
    rel = relative_change(a_over, b_over)
    n_ex = sum(mc["per_language"][g]["n"] for g in shared)
    row = [bench, mb["primary_metric"], num(a_over), num(b_over), num(b_over - a_over, True),
           (num(rel, True) + "%") if rel is not None else "n/a", ci or "(no predictions)",
           f"{len(shared)} langs / {n_ex} ex", "; ".join(notes)]
    lines: list[str] = []
    if by_language:
        lines = [f"#### {bench} ({mb['primary_metric']})", "",
                 md_table(["lang", "n", "baseline", "candidate", "Δ", "Δ%", "95% CI of Δ",
                           "p (Holm)", "verdict"], rows), ""]
    return row, lines


def compare(args: argparse.Namespace) -> int:
    default_run = args.run
    base = Side(args.results_dir, args.baseline, default_run)
    sides = [Side(args.results_dir, c, default_run) for c in args.candidate]
    try:
        for s in [base, *sides]:
            s.resolve()
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    for s in [base, *sides]:
        if s.run_json().get("synthetic") and not args.allow_synthetic:
            print(f"{s.label} is a SYNTHETIC (mock) run; pass --allow-synthetic to compare it anyway",
                  file=sys.stderr)
            return 1
    benches = args.benchmarks or sorted(
        {p.parent.name for s in [base, *sides] for p in s.dir.glob("*/metrics.json")})  # type: ignore[union-attr]
    out = ["# Comparison", "",
           f"Baseline: `{base.label}`. Positive Δ = candidate better (all metrics are 0-100, higher is "
           "better). Overall = macro-average over languages that are ok for both models. "
           "CI/p are paired over examples and cover test-set noise only, not training-run variance.", ""]
    for cand in sides:
        rows, detail = [], []
        for b in benches:
            row, lines = compare_benchmark(base, cand, b, args.by_language)
            rows.append(row)
            detail += lines
        out += [f"## `{cand.label}` vs `{base.label}`", "",
                md_table(["benchmark", "metric", "baseline", "candidate", "Δ", "Δ%",
                          "95% CI of Δ", "coverage", "notes"], rows), ""] + detail
    text = "\n".join(out)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    print(text)
    return 0


def coverage(args: argparse.Namespace) -> int:
    """Language x benchmark matrix. Cells: the score, `n/a` (dataset does not ship the language),
    `FAIL` (the run failed on it) or `--` (dataset has it, nothing was run). A real zero is `0.0`."""
    cfg = yaml.safe_load(open(args.benchmarks_config, encoding="utf-8"))["benchmarks"]
    benches = args.benchmarks or list(cfg)
    runs: dict[str, dict[str, Any]] = {}
    if args.model:
        for m in args.model:
            side = Side(args.results_dir, m, args.run)
            try:
                side.resolve()
            except FileNotFoundError as exc:
                print(exc, file=sys.stderr)
                return 1
            runs[side.label] = {b: side.metrics(b) for b in benches}
    langs = sorted({g for b in benches for g in cfg[b]["languages"]})
    out = ["# Benchmark coverage by language", ""]
    if not runs:
        rows = [[g] + [("x" if g in cfg[b]["languages"] else "n/a") for b in benches] for g in langs]
        n_row = ["**languages**"] + [f"**{len(cfg[b]['languages'])}**" for b in benches]
        out += ["`x` = the dataset ships this language; `n/a` = it does not (so no result can exist).", "",
                md_table(["lang"] + benches, rows + [n_row])]
    for label, per_bench in runs.items():
        rows = []
        for g in langs:
            cells = []
            for b in benches:
                if g not in cfg[b]["languages"]:
                    cells.append("n/a")
                    continue
                m = per_bench[b]
                s = (m or {}).get("per_language", {}).get(g)
                cells.append("--" if not s else "FAIL" if s["status"] == "failed"
                             else "n/a" if s["status"] == "unsupported" else num(s["primary"]))
            rows.append([g] + cells)
        out += [f"## {label}", "", "Score = ok; `n/a` = not in dataset; `FAIL` = run failed on it; "
                "`--` = in dataset but no result.", "", md_table(["lang"] + benches, rows), ""]
    text = "\n".join(out)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m eval.compare", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", help="model, or RUN/MODEL")
    p.add_argument("--candidate", nargs="+", help="model(s), or RUN/MODEL")
    p.add_argument("--run", default=None, help="default run id for refs given without one (default: latest)")
    p.add_argument("--benchmarks", nargs="+")
    p.add_argument("--by-language", action="store_true", help="add a per-language table per benchmark")
    p.add_argument("--coverage", action="store_true", help="language x benchmark coverage instead")
    p.add_argument("--model", nargs="+", help="with --coverage: models whose results to overlay")
    p.add_argument("--out", help="also write the Markdown here")
    p.add_argument("--allow-synthetic", action="store_true")
    p.add_argument("--results-dir", default=DEFAULT_RESULTS)
    p.add_argument("--benchmarks-config", default="configs/benchmarks.yaml")
    a = p.parse_args(argv)
    stdout_safe()
    if a.coverage:
        return coverage(a)
    if not (a.baseline and a.candidate):
        p.error("--baseline and --candidate are required (or use --coverage)")
    return compare(a)


if __name__ == "__main__":
    sys.exit(main())
