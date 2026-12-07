"""The per-item results table: one row per (run, model, task, language, item).

  python -m eval.table build                 # results/*/*/*/predictions/*.jsonl -> results/items.parquet
  python -m eval.table info                  # what the table holds, duplicates, coverage
  python -m eval.table check                 # re-derive every stored score from the table alone

This table is the foundation for everything downstream: scores, confidence intervals, tiers and
the three views are computed from it and from nothing else. The runner's `predictions/*.jsonl`
and `run.json` remain the source of truth written during a run; this module only flattens them,
so the table can always be rebuilt (and rebuilt rows are byte-identical for the same inputs).

Columns, in order (the first ten are the contract; the rest make every score re-derivable and the
item viewer self-contained):

  model        model id from models.yaml
  checkpoint   identity of the weights: `<base revision, 12 hex>` or `<base>+adapter:<adapter
               SHA-256, 12 hex>`; `unversioned` when the run did not record one. Two checkpoints of
               one training run differ here even if `model` were reused.
  seed         the EVALUATION seed (few-shot selection and --limit subsets). Not a training seed.
  task         benchmark name (afrimmlu, flores200_en2x, ...)
  language     language code
  item_id      example id (unique within task + language)
  prompt_hash  SHA-256[:16] of the exact rendered prompt, chat formatting included. The same frozen
               prompt gives the same hash for every model sharing a chat template.
  prediction   what was scored: the chosen answer, the generated translation, the extracted number.
               Strings as they are; numbers and other values as JSON text. Empty string = no output.
  gold         the reference, serialised the same way
  logprob      log P(prediction | prompt) for log-likelihood tasks; null for generation tasks (the
               generator does not return sequence log-probabilities)

  run_id, synthetic, benchmark_version, template_id, group, train_seed
  correct      true / false for right-or-wrong tasks, null for graded ones (translation)
  score        per-item value on the 0-100 scale the metrics use
  logprobs     JSON {choice: log P(choice | prompt)} for log-likelihood tasks (so log P(gold) is
               here too); option_mass = sum of exp(logprobs), the share of probability on valid answers
  detail       the record's scoring detail verbatim (sufficient statistics for slot F1, extraction
               status for generated answers, ...)
  inputs, raw_output, rendered_prompt, note, warnings    for the item viewer
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from eval.results import DEFAULT_RESULTS, read_json, read_jsonl, stdout_safe

DEFAULT_TABLE = "items.parquet"

# The ten contract columns come first, in the order they were specified.
CORE_COLUMNS = ["model", "checkpoint", "seed", "task", "language", "item_id", "prompt_hash",
                "prediction", "gold", "logprob"]

SCHEMA = pa.schema([
    ("model", pa.string()), ("checkpoint", pa.string()), ("seed", pa.int64()),
    ("task", pa.string()), ("language", pa.string()), ("item_id", pa.string()),
    ("prompt_hash", pa.string()), ("prediction", pa.string()), ("gold", pa.string()),
    ("logprob", pa.float64()),
    ("run_id", pa.string()), ("synthetic", pa.bool_()), ("benchmark_version", pa.string()),
    ("template_id", pa.string()), ("group", pa.string()), ("train_seed", pa.int64()),
    ("correct", pa.bool_()), ("score", pa.float64()),
    ("logprobs", pa.string()), ("option_mass", pa.float64()), ("detail", pa.string()),
    ("inputs", pa.string()), ("raw_output", pa.string()), ("rendered_prompt", pa.string()),
    ("note", pa.string()), ("warnings", pa.string()),
])
COLUMNS = SCHEMA.names
KEY = ("run_id", "model", "task", "language", "item_id")


# ----------------------------------------------------------------------------- one row


def prompt_hash(rendered_prompt: str) -> str:
    return hashlib.sha256(rendered_prompt.encode("utf-8")).hexdigest()[:16]


def serialise(value: Any) -> str | None:
    """Predictions and golds have mixed types across tasks (letters, labels, text, numbers); a
    column needs one. Strings stay as they are, everything else becomes JSON text."""
    if value is None:
        return None
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def checkpoint_id(model_meta: dict[str, Any] | None) -> str:
    """Identity of the weights from the run's recorded model metadata."""
    m = model_meta or {}
    rev = m.get("revision_resolved")
    if not rev:
        base = "unversioned"
    elif len(rev) == 40 and all(c in "0123456789abcdef" for c in rev):
        base = rev[:12]
    else:  # local path or other free text: hash it so the id stays short and stable
        base = hashlib.sha256(rev.encode()).hexdigest()[:12]
    adapter = m.get("adapter") or {}
    if adapter.get("sha256"):
        return f"{base}+adapter:{adapter['sha256'][:12]}"
    return base


def record_to_row(rec: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    """Flatten one prediction record plus its run's metadata into a table row."""
    detail = rec.get("detail") or {}
    logprobs = detail.get("logprobs")
    pred = rec["prediction"]
    logprob = None
    if isinstance(logprobs, dict) and pred in logprobs:
        logprob = float(logprobs[pred])
    model_meta = run.get("model") or {}
    train_seed = (model_meta.get("training") or {}).get("seed")
    return {
        "model": rec["model_id"],
        "checkpoint": checkpoint_id(model_meta),
        "seed": int(run["settings"]["seed"]),
        "task": rec["benchmark"],
        "language": rec["language"],
        "item_id": str(rec["id"]),
        "prompt_hash": prompt_hash(rec["rendered_prompt"]),
        "prediction": serialise(pred),
        "gold": serialise(rec["reference"]),
        "logprob": logprob,
        "run_id": rec["run_id"],
        "synthetic": bool(run.get("synthetic")),
        "benchmark_version": rec["benchmark_version"],
        "template_id": rec.get("template_id"),
        "group": rec.get("group"),
        "train_seed": int(train_seed) if isinstance(train_seed, int) else None,
        "correct": rec.get("correct"),
        "score": float(rec["value"]),
        "logprobs": json.dumps(logprobs, ensure_ascii=False) if logprobs is not None else None,
        "option_mass": detail.get("option_mass"),
        "detail": json.dumps(detail, ensure_ascii=False, sort_keys=True),
        "inputs": json.dumps(rec.get("inputs"), ensure_ascii=False),
        "raw_output": rec.get("raw_output"),
        "rendered_prompt": rec["rendered_prompt"],
        "note": rec.get("note"),
        "warnings": json.dumps(rec.get("warnings") or [], ensure_ascii=False),
    }


# ----------------------------------------------------------------------------- build / load


def iter_prediction_files(results_dir: Path, runs: list[str] | None = None):
    """(run_id, model_id, task, language, path) for every saved predictions file."""
    for run_json in sorted(results_dir.glob("*/*/run.json")):
        run_id, model_id = run_json.parent.parent.name, run_json.parent.name
        if runs and run_id not in runs:
            continue
        for f in sorted(run_json.parent.glob("*/predictions/*.jsonl")):
            yield run_id, model_id, f.parent.parent.name, f.stem, f


def build_rows(results_dir: Path, runs: list[str] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    run_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for run_id, model_id, _task, _lang, f in iter_prediction_files(results_dir, runs):
        run = run_cache.setdefault((run_id, model_id), read_json(results_dir / run_id / model_id / "run.json"))
        rows += [record_to_row(rec, run) for rec in read_jsonl(f)]
    dup = [k for k, n in Counter(tuple(r[c] for c in KEY) for r in rows).items() if n > 1]
    if dup:
        raise ValueError(f"{len(dup)} duplicate rows on {KEY}, e.g. {dup[0]}: example ids must be "
                         "unique within a task and language")
    rows.sort(key=lambda r: tuple(r[c] for c in KEY))
    return rows


def write_table(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)


def read_table(path: str | Path) -> pa.Table:
    return pq.read_table(path)


def table_rows(table: pa.Table, **where: Any) -> list[dict[str, Any]]:
    """Rows as dicts, optionally filtered by equality on columns: table_rows(t, task="afrimmlu")."""
    for col, val in where.items():
        if col not in table.column_names:
            raise KeyError(f"no column {col!r}")
        vals = val if isinstance(val, (list, tuple, set)) else [val]
        table = table.filter(pc.is_in(table[col], value_set=pa.array(list(vals))))
    return table.to_pylist()


# ----------------------------------------------------------------------------- re-derivation


def derive_primary(task: str, rows: list[dict[str, Any]]) -> float:
    """The headline metric of one (run, model, task, language) computed from table rows only.

    Uses the same sufficient statistics as the comparison bootstrap (eval.compare.stat_spec), so
    this is the number a confidence interval is built around."""
    from eval.compare import stat_spec

    make, score = stat_spec(task)
    recs = [{"prediction": r["prediction"], "reference": r["gold"], "value": r["score"],
             "detail": json.loads(r["detail"])} for r in rows]
    return float(score(make(recs).sum(axis=0)))


def check(results_dir: Path, table: pa.Table, tol: float = 1e-6) -> list[str]:
    """Recompute each language's primary score from the table and compare it with the score the
    runner stored in metrics.json. Returns a list of problems (empty = every score derives)."""
    rows = table.to_pylist()
    by_unit: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_unit[(r["run_id"], r["model"], r["task"], r["language"])].append(r)
    problems: list[str] = []
    for (run_id, model, task, lang), rs in sorted(by_unit.items()):
        mfile = results_dir / run_id / model / task / "metrics.json"
        if not mfile.exists():
            problems.append(f"{run_id}/{model}/{task}/{lang}: no metrics.json")
            continue
        stored = read_json(mfile)["per_language"].get(lang)
        if not stored or stored.get("status") != "ok":
            problems.append(f"{run_id}/{model}/{task}/{lang}: not ok in metrics.json")
            continue
        if stored["n"] != len(rs):
            problems.append(f"{run_id}/{model}/{task}/{lang}: n {len(rs)} in table vs {stored['n']} stored")
            continue
        got = derive_primary(task, rs)
        if not np.isclose(got, stored["primary"], atol=tol, rtol=0):
            problems.append(f"{run_id}/{model}/{task}/{lang}: derived {got:.6f} vs stored {stored['primary']:.6f}")
    return problems


# ----------------------------------------------------------------------------- CLI


def info(table: pa.Table) -> str:
    rows = table.select(["run_id", "model", "checkpoint", "seed", "task", "language", "prompt_hash",
                         "logprob"]).to_pylist()
    lines = [f"{len(rows)} rows, {table.nbytes / 1e6:.1f} MB in memory", ""]
    per_model = Counter((r["run_id"], r["model"], r["checkpoint"], r["seed"]) for r in rows)
    lines.append("run / model / checkpoint / seed -> rows")
    lines += [f"  {a} / {b} / {c} / seed {d}: {n}" for (a, b, c, d), n in sorted(per_model.items())]
    per_task = defaultdict(set)
    for r in rows:
        per_task[r["task"]].add(r["language"])
    lines += ["", "task -> languages"]
    lines += [f"  {t}: {len(ls)} ({' '.join(sorted(ls))})" for t, ls in sorted(per_task.items())]
    lines += ["", f"{sum(r['logprob'] is not None for r in rows)} rows carry a log-probability "
              "(log-likelihood tasks only)"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m eval.table", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["build", "info", "check"])
    p.add_argument("--results-dir", default=DEFAULT_RESULTS)
    p.add_argument("--table", default=None, help=f"default: <results-dir>/{DEFAULT_TABLE}")
    p.add_argument("--run", nargs="+", help="build: only these run ids")
    p.add_argument("--allow-synthetic", action="store_true",
                   help="build: include rows from the mock model (excluded by default)")
    a = p.parse_args(argv)
    stdout_safe()
    results = Path(a.results_dir)
    path = Path(a.table) if a.table else results / DEFAULT_TABLE
    if a.command == "build":
        rows = build_rows(results, a.run)
        if not a.allow_synthetic:
            skipped = sum(r["synthetic"] for r in rows)
            rows = [r for r in rows if not r["synthetic"]]
            if skipped:
                print(f"left out {skipped} synthetic (mock) rows; --allow-synthetic keeps them")
        if not rows:
            print(f"no prediction files under {results}", file=sys.stderr)
            return 1
        write_table(rows, path)
        print(f"wrote {len(rows)} rows -> {path}")
        return 0
    if not path.exists():
        print(f"{path} does not exist; run `python -m eval.table build` first", file=sys.stderr)
        return 1
    table = read_table(path)
    if a.command == "info":
        print(info(table))
        return 0
    problems = check(results, table)
    units = len({(r["run_id"], r["model"], r["task"], r["language"]) for r in table.select(
        ["run_id", "model", "task", "language"]).to_pylist()})
    for line in problems:
        print("MISMATCH", line, file=sys.stderr)
    print(f"{units - len(problems)}/{units} (run, model, task, language) scores re-derived from the table")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
