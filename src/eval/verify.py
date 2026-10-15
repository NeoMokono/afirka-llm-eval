"""Check configs/benchmarks.yaml against the real datasets.

  python -m eval.verify                       # every benchmark, every language (downloads data)
  python -m eval.verify --benchmarks sib200 --languages zul xho

For each (benchmark, language) it loads the evaluation split through the same adapter the
runner uses and checks: row count equals `expected_n`, labels belong to the declared label sets,
and the pinned revision is still the dataset's current head (a moved head is a notice, not a
failure: the pinned revision is what runs). Exit code 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import sys

from eval.benchmarks import BENCHMARK_NAMES, get_benchmark, load_benchmarks_config
from eval.data import DataUnavailable, UnsupportedLanguage
from eval.metrics import parse_slots


def expected_n(cfg: dict, language: str) -> int | None:
    exp = cfg.get("expected_n", {})
    split = cfg.get("eval_split", "test")
    return exp.get(f"{split}_{language}", exp.get(split))


def check_labels(name: str, cfg: dict, examples: list) -> str | None:
    if name == "injongo_intent":
        extra = {e.reference for e in examples} - set(cfg["intents"])
        return f"unknown intents {sorted(extra)}" if extra else None
    if name == "injongo_slots":
        used = {lab for e in examples for lab, _ in parse_slots(e.reference, colon_safe=True)}
        return f"unknown slot labels {sorted(used - set(cfg['slot_labels']))}" if used - set(cfg["slot_labels"]) else None
    return None  # other adapters validate labels while loading and raise on anything unexpected


def head_revision(dataset: str) -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().dataset_info(dataset).sha
    except Exception:  # noqa: BLE001 - offline: skip the notice
        return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m eval.verify", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmarks", nargs="+", default=BENCHMARK_NAMES)
    p.add_argument("--languages", nargs="+", default=["all"])
    p.add_argument("--benchmarks-config", default="configs/benchmarks.yaml")
    p.add_argument("--data-root", default=None)
    a = p.parse_args(argv)
    cfg_all = load_benchmarks_config(a.benchmarks_config)
    bad = 0
    for name in a.benchmarks:
        bench = get_benchmark(name, cfg_all, a.data_root)
        cfg = cfg_all[name]
        langs = list(bench.languages) if a.languages == ["all"] else a.languages
        problems, checked = [], 0
        for lang in langs:
            try:
                ex = bench.load(lang)
            except UnsupportedLanguage:
                problems.append(f"{lang}: not in dataset")
                continue
            except (DataUnavailable, ValueError, KeyError) as exc:
                problems.append(f"{lang}: {type(exc).__name__}: {exc}")
                continue
            checked += 1
            want = expected_n(cfg, lang)
            if want is not None and len(ex) != want:
                problems.append(f"{lang}: {len(ex)} rows, expected {want}")
            msg = check_labels(name, cfg, ex)
            if msg:
                problems.append(f"{lang}: {msg}")
        head = None if a.data_root else head_revision(cfg["dataset"])
        note = f" (dataset head moved to {head[:10]})" if head and head != cfg.get("revision") else ""
        print(f"{'FAIL' if problems else 'ok  '} {name}: {checked}/{len(langs)} languages checked, "
              f"revision {cfg.get('revision', '')[:10]}{note}")
        for pr in problems:
            print(f"       {pr}")
        bad += bool(problems)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
