"""Reading and writing results, plus the sample reports.

Layout (everything under results/, which git ignores):

  results/<run_id>/<model_id>/run.json                       status, model + environment metadata
  results/<run_id>/<model_id>/<benchmark>/metrics.json       scores, per-language, protocol, status
  results/<run_id>/<model_id>/<benchmark>/predictions/<lang>.jsonl   per-example records (optional)
  results/<run_id>/<model_id>/<benchmark>/samples.md         3-5 inspectable examples (always)

Statuses are explicit so a missing number is never mistaken for a zero:
  language: ok | failed | unsupported      (absent = not run)
  run:      running | complete | partial | failed | interrupted   (a `running` run whose
            heartbeat is old crashed or was killed)
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_RESULTS = "results"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, obj: Any) -> None:
    """Write via a temp file + rename so a crash never leaves a half-written metrics file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, sort_keys=False)
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def git_info(repo: Path | None = None) -> dict[str, Any]:
    cwd = repo or Path(__file__).resolve().parent
    try:
        def run(*a: str) -> str:
            return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True,
                                  timeout=10, check=True).stdout.strip()

        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except Exception:  # noqa: BLE001 - not a git checkout, or git missing
        return {"commit": None, "dirty": None}


def model_dir(root: str | Path, run_id: str, model_id: str) -> Path:
    return Path(root) / run_id / model_id


def list_runs(root: str | Path) -> list[str]:
    r = Path(root)
    return sorted(p.name for p in r.iterdir() if p.is_dir()) if r.is_dir() else []


def resolve_run(root: str | Path, model_id: str, benchmark: str | None, run_id: str | None) -> str:
    """The given run id, or the most recent run holding this model (and benchmark)."""
    if run_id:
        return run_id
    for rid in reversed(list_runs(root)):
        d = model_dir(root, rid, model_id)
        if d.is_dir() and (benchmark is None or (d / benchmark / "metrics.json").exists()):
            return rid
    raise FileNotFoundError(f"no run under {root} has model {model_id!r}"
                            + (f" with benchmark {benchmark!r}" if benchmark else ""))


# ----------------------------------------------------------------------------- aggregation


def aggregate(per_language: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Overall = unweighted mean over languages whose status is ok (each language counts once,
    whatever its size). Languages that are unsupported or failed are excluded and listed."""
    ok = {k: v for k, v in per_language.items() if v.get("status") == "ok"}
    if not ok:
        return {"primary": None, "metrics": {}, "n_examples": 0, "n_languages": 0, "groups": {},
                "aggregation": "macro-average over languages with status ok"}

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs)

    names = sorted({m for v in ok.values() for m in v["metrics"]})
    metrics = {m: mean([v["metrics"][m] for v in ok.values() if m in v["metrics"]]) for m in names}
    groups: dict[str, dict[str, float]] = {}
    for v in ok.values():
        for g, s in v.get("groups", {}).items():
            acc = groups.setdefault(g, {"n": 0, "_vals": []})
            acc["n"] += s["n"]
            acc["_vals"].append(s["value"])
    groups = {g: {"n": a["n"], "value": mean(a["_vals"])} for g, a in sorted(groups.items())}
    return {
        "primary": mean([v["primary"] for v in ok.values()]),
        "metrics": metrics,
        "n_examples": sum(v["n"] for v in ok.values()),
        "n_languages": len(ok),
        "groups": groups,
        "aggregation": "macro-average over languages with status ok",
    }


# ----------------------------------------------------------------------------- sample reports


def select_samples(records: list[dict[str, Any]], n: int = 5, seed: int = 0) -> list[dict[str, Any]]:
    """A small, deterministic, varied set of examples to read.

    Tasks with a correct/incorrect outcome: up to 2 correct, 2 incorrect and 1 with a warning
    (parse problem), topped up from whatever is left. Tasks scored by a continuous metric
    (translation): spread across the score range from worst to best. Languages are rotated so
    one language does not fill the report.
    """
    if not records:
        return []
    rng = random.Random(f"samples|{seed}")
    ordered = sorted(records, key=lambda r: (r["language"], r["id"]))
    rng.shuffle(ordered)

    def spread(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        out, seen = [], set()
        for r in pool:  # first pass: new languages only
            if r["language"] not in seen and len(out) < k:
                out.append(r)
                seen.add(r["language"])
        for r in pool:
            if len(out) < k and r not in out:
                out.append(r)
        return out

    if all(r.get("correct") is None for r in records):
        by_score = sorted(ordered, key=lambda r: r["value"])
        idx = sorted({round(i * (len(by_score) - 1) / max(n - 1, 1)) for i in range(n)})
        return [by_score[i] for i in idx][:n]

    right = spread([r for r in ordered if r["correct"]], 2)
    wrong = spread([r for r in ordered if r["correct"] is False], 2)
    warned = spread([r for r in ordered if r["warnings"] and r not in right + wrong], 1)
    chosen = right + wrong + warned
    rest = [r for r in ordered if r not in chosen]
    chosen += spread(rest, n - len(chosen))
    return chosen[:n]


def _clip(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    head = limit // 2
    return f"{text[:head]}\n[... {len(text) - limit} characters omitted ...]\n{text[-(limit - head):]}"


def _fmt(v: Any) -> str:
    if v == "":
        return "(empty)"
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def render_example(rec: dict[str, Any], protocol: dict[str, Any] | None = None,
                   prompt_chars: int = 3000, index: int | None = None) -> str:
    """One example as plain Markdown: everything needed to audit a single score."""
    mark = {True: "correct", False: "INCORRECT", None: "scored by metric"}[rec.get("correct")]
    title = f"{rec['language']} | {rec['id']} | {mark}"
    lines = [f"### {index}. {title}" if index else f"### {title}", ""]
    lines.append(f"- **Benchmark**: {rec['benchmark']} ({rec['benchmark_version']})")
    lines.append(f"- **Model**: {rec['model_id']}   **Run**: {rec['run_id']}")
    if rec.get("group"):
        lines.append(f"- **Group**: {rec['group']}")
    if protocol:
        lines.append(f"- **Template** `{protocol.get('template_id')}`, {protocol.get('shots')}-shot: "
                     f"{protocol.get('instruction')}")
        lines.append(f"- **Scoring method**: {protocol.get('scoring')}")
    lines.append("- **Input**:")
    for k, v in rec["inputs"].items():
        lines.append(f"  - {k}: {_fmt(v)}")
    lines.append(f"- **Reference**: {_fmt(rec['reference'])}")
    lines.append(f"- **Raw model output**: {_fmt(rec['raw_output'])!s}")
    lines.append(f"- **Prediction used for scoring**: {_fmt(rec['prediction'])}")
    lines.append(f"- **Correct**: {_fmt(rec['correct'])}   **Per-example value** (0-100): {rec['value']:.1f}")
    lines.append(f"- **Scoring explanation**: {rec['note']}")
    lines.append("- **Warnings**: " + ("; ".join(rec["warnings"]) if rec["warnings"] else "none"))
    lines += ["", "Rendered prompt (exactly what the model received, including chat formatting):",
              "", "````text", _clip(rec["rendered_prompt"], prompt_chars), "````", ""]
    return "\n".join(lines)


def render_samples(records: list[dict[str, Any]], metrics: dict[str, Any], n: int = 5) -> str:
    proto = metrics.get("protocol", {})
    prim = metrics["overall"]["primary"]
    headline = f"{prim:.2f}" if prim is not None else "n/a"
    head = [
        f"# Sample report: {metrics['benchmark']} | {metrics['model_id']} | run {metrics['run_id']}",
        "",
        f"Benchmark version: `{metrics['benchmark_version']}`. Status: {metrics['status']}. "
        f"Headline {metrics['primary_metric']} (macro-average over languages): {headline}.",
        "",
        "A handful of examples chosen to be read, not a random or representative sample of "
        "errors. Full per-example records are in `predictions/*.jsonl` when saved.",
        "",
    ]
    if metrics.get("synthetic"):
        head.insert(2, "**SYNTHETIC: produced by the mock model; scores are meaningless.**\n")
    body = [render_example(r, proto, prompt_chars=6000, index=i)
            for i, r in enumerate(select_samples(records, n), 1)]
    return "\n".join(head + body)


def stdout_safe() -> None:
    """Make printing non-ASCII language text safe on terminals with a narrow default encoding."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
