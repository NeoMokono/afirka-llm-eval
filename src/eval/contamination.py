"""Flag benchmark test examples whose text also appears in training data (n-gram overlap).

  python -m eval.contamination --train-data path/to/train_dir --benchmarks sib200 flores200_en2x \\
      --languages zul xho --ngram 13 --out results/contamination.json

Training data: JSONL files (or directories of them) whose records hold `messages[].content`, or
`text`. A benchmark example is FLAGGED if any ngram-word window of any of its text fields
(question, passage, premise, source and reference sentence, ...) occurs in the training data; texts
shorter than the window (but at least MIN_TOKENS words) are flagged if they occur contiguously
anywhere inside a training message.

This is a screening tool, NOT an audit. It finds verbatim and near-verbatim reuse in the files
you point it at. It cannot see paraphrase, translation of a test item, other splits of the same
source, pretraining data, or training files you did not pass. "0 flagged" is therefore never
evidence that a benchmark is clean; it is only the absence of this particular evidence.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from eval.benchmarks import BENCHMARK_NAMES, UnsupportedLanguage, get_benchmark, load_benchmarks_config
from eval.data import DataUnavailable

MIN_TOKENS = 6  # ignore labels, numbers and fields so short that a match would be chance


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def example_texts(inputs: dict[str, Any], reference: Any) -> list[str]:
    out: list[str] = []

    def walk(v: Any) -> None:
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)

    walk(list(inputs.values()))
    walk(reference)
    return [t for t in out if len(tokens(t)) >= MIN_TOKENS]


def windows(toks: list[str], n: int) -> Iterator[str]:
    for i in range(len(toks) - n + 1):
        yield " ".join(toks[i : i + n])


def train_texts(paths: list[Path]) -> Iterator[tuple[str, str]]:
    """(source file name, text) for every message / text field in the training files."""
    files: list[Path] = []
    for p in paths:
        files += sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if isinstance(rec.get("messages"), list):
                    for m in rec["messages"]:
                        if isinstance(m.get("content"), str):
                            yield f.name, m["content"]
                elif isinstance(rec.get("text"), str):
                    yield f.name, rec["text"]


def find_overlaps(test: dict[str, list[list[str]]], paths: list[Path], n: int
                  ) -> dict[str, dict[str, Any]]:
    """test: example key -> token lists of its text fields. Returns flagged keys -> first evidence.

    Fields of >= n tokens are matched by n-gram. Shorter fields (MIN_TOKENS..n-1 tokens) cannot form
    an n-gram, so they are matched as a whole contiguous phrase inside any training message, found
    through an index on their first three tokens. Short phrases match by chance more easily; the
    evidence stored with each flag lets you judge."""
    index: dict[str, set[str]] = {}                          # n-gram -> keys containing it
    short: dict[tuple[str, ...], list[tuple[str, tuple[str, ...]]]] = {}   # first 3 tokens -> phrases
    for key, fields in test.items():
        for toks in fields:
            if len(toks) >= n:
                for w in windows(toks, n):
                    index.setdefault(w, set()).add(key)
            elif len(toks) >= MIN_TOKENS:
                short.setdefault(tuple(toks[:3]), []).append((key, tuple(toks)))
    flagged: dict[str, dict[str, Any]] = {}
    for source, text in train_texts(paths):
        toks = tokens(text)
        if len(toks) >= n:
            for w in windows(toks, n):
                for key in index.get(w, ()):
                    flagged.setdefault(key, {"file": source, "match": w, "kind": f"{n}-gram"})
        if short:
            for i in range(len(toks) - MIN_TOKENS + 1):
                for key, phrase in short.get(tuple(toks[i : i + 3]), ()):
                    if tuple(toks[i : i + len(phrase)]) == phrase:
                        flagged.setdefault(key, {"file": source, "match": " ".join(phrase),
                                                 "kind": "short phrase"})
    return flagged


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m eval.contamination", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-data", nargs="+", required=True, type=Path)
    p.add_argument("--benchmarks", nargs="+", default=BENCHMARK_NAMES)
    p.add_argument("--languages", nargs="+", default=["all"])
    p.add_argument("--ngram", type=int, default=13)
    p.add_argument("--out", type=Path)
    p.add_argument("--benchmarks-config", default="configs/benchmarks.yaml")
    p.add_argument("--data-root", default=None)
    a = p.parse_args(argv)
    cfg = load_benchmarks_config(a.benchmarks_config)
    report: dict[str, Any] = {"ngram": a.ngram, "train_data": [str(x) for x in a.train_data],
                              "caveat": "screening only; 0 flagged is not evidence of no contamination",
                              "results": {}}
    test: dict[str, list[list[str]]] = {}     # key "<benchmark>|<example id>" -> token lists
    owner: dict[str, tuple[str, str]] = {}    # key -> (benchmark, language)
    for name in a.benchmarks:
        bench = get_benchmark(name, cfg, a.data_root)
        langs = list(bench.languages) if a.languages == ["all"] else a.languages
        for lang in langs:
            try:
                for ex in bench.load(lang):
                    key = f"{name}|{ex.id}"
                    test[key] = [tokens(t) for t in example_texts(ex.inputs, ex.reference)]
                    owner[key] = (name, lang)
            except (UnsupportedLanguage, DataUnavailable) as exc:
                print(f"{name} {lang}: skipped ({exc})", file=sys.stderr)
    flagged = find_overlaps(test, a.train_data, a.ngram)     # one pass over the training data
    for name in a.benchmarks:
        per_lang: dict[str, Any] = {}
        for lang in sorted({lg for b, lg in owner.values() if b == name}):
            keys = [k for k, (b, lg) in owner.items() if b == name and lg == lang]
            hits = [k for k in keys if k in flagged]
            per_lang[lang] = {"n": len(keys), "flagged": len(hits),
                              "pct": round(100 * len(hits) / len(keys), 2),
                              "examples": {k.split("|", 1)[1]: flagged[k] for k in hits[:3]}}
        report["results"][name] = per_lang
        total = sum(v["n"] for v in per_lang.values())
        hit = sum(v["flagged"] for v in per_lang.values())
        print(f"{name}: {hit}/{total} test examples flagged ({100 * hit / max(total, 1):.1f}%)")
        for lang, v in per_lang.items():
            if v["flagged"]:
                print(f"    {lang}: {v['flagged']}/{v['n']}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {a.out}")
    print("\nNote: screening only. 0 flagged does not show a benchmark is clean (see --help).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
