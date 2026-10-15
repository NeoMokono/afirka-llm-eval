"""Benchmark adapters.

A benchmark adapter does four things and nothing else:
  load(language)            -> examples from the pinned dataset revision
  request(example)          -> the task text (+ answer choices, for scored tasks) the model gets
  score(example, ..., resp) -> prediction, correctness and a human-readable scoring note
  summarize(records)        -> task metrics for one language

Tasks differ (letter choice, label words, translation, maths, extraction) so there is no shared
prompt format: each module owns its template, and `protocol()` records it with every result.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from eval.data import UnsupportedLanguage  # re-exported for callers
from eval.metrics import accuracy, macro_f1, per_class_prf

__all__ = ["Benchmark", "ChoiceBenchmark", "Example", "Request", "UnsupportedLanguage",
           "get_benchmark", "load_benchmarks_config", "BENCHMARK_NAMES"]

# name -> (module, class). Two benchmarks share a module where one dataset yields two tasks.
REGISTRY: dict[str, tuple[str, str]] = {
    "afrimmlu": ("afrimmlu", "Afrimmlu"),
    "afrixnli": ("afrixnli", "Afrixnli"),
    "flores200_en2x": ("flores200", "Flores200"),
    "flores200_x2en": ("flores200", "Flores200"),
    "afrimgsm": ("afrimgsm", "Afrimgsm"),
    "belebele": ("belebele", "Belebele"),
    "injongo_intent": ("injongo", "InjongoIntent"),
    "injongo_slots": ("injongo", "InjongoSlots"),
    "sib200": ("sib200", "Sib200"),
}
BENCHMARK_NAMES = list(REGISTRY)
LOW_OPTION_MASS = 0.5  # below this, flag the example (see ChoiceBenchmark.score)


@dataclass
class Example:
    id: str
    language: str
    inputs: dict[str, Any]       # the fields shown in reports (question, premise, source, ...)
    reference: Any               # gold label / answer / reference translation
    group: str | None = None     # subject, topic, ... for per-category breakdowns


@dataclass
class Request:
    prompt: str                          # task text; the model adapter adds chat formatting
    choices: list[str] | None = None     # score these continuations (no free generation)
    max_new_tokens: int = 0              # generate up to this many tokens (when choices is None)
    stop: tuple[str, ...] = ()


def load_benchmarks_config(path: str | Path) -> dict[str, dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["benchmarks"]


def get_benchmark(
    name: str,
    config: dict[str, dict[str, Any]],
    data_root: str | Path | None = None,
    shots: int | None = None,
    seed: int = 0,
) -> Benchmark:
    if name not in REGISTRY:
        raise KeyError(f"unknown benchmark {name!r}; known: {', '.join(REGISTRY)}")
    if name not in config:
        raise KeyError(f"benchmark {name!r} is not in the benchmarks config")
    module, cls = REGISTRY[name]
    klass = getattr(importlib.import_module(f"eval.benchmarks.{module}"), cls)
    return klass(name, config[name], data_root=data_root, shots=shots, seed=seed)


def pick_shots(pool: list[Example], k: int, seed: int, distinct: str = "") -> list[Example]:
    """Deterministic few-shot selection: a seeded sample from `pool`, covering as many distinct
    values of `distinct` (a `group` or a reference) as possible. Same seed => same shots for
    every model, which is what makes base/SFT comparisons controlled."""
    if k <= 0 or not pool:
        return []
    rng = random.Random(f"shots|{seed}")
    shuffled = pool[:]
    rng.shuffle(shuffled)
    if not distinct:
        return shuffled[:k]
    chosen, seen = [], set()
    for ex in shuffled:
        key = ex.group if distinct == "group" else ex.reference
        if key not in seen:
            seen.add(key)
            chosen.append(ex)
    rest = [e for e in shuffled if e not in chosen]
    return (chosen + rest)[:k]


class Benchmark:
    """Base class. Subclasses set the class attributes and implement the four methods above."""

    kind = "choice"                # "choice" (log-likelihood scored) or "generate"
    primary = "accuracy"           # key in summarize()["metrics"] used as the headline score
    template_id = ""               # bump when the prompt or scoring changes
    instruction = ""               # fixed task instruction, shown in sample reports
    scoring = ""                   # one-line description of how predictions are scored
    max_shots = 64

    def __init__(self, name: str, cfg: dict[str, Any], data_root=None, shots=None, seed: int = 0):
        self.name = name
        self.cfg = cfg
        self.data_root = data_root
        self.seed = seed
        self.shots = int(cfg.get("shots", 0) if shots is None else shots)
        if self.shots > self.max_shots:
            raise ValueError(f"{name}: at most {self.max_shots} shots are supported")
        self._cache: dict[str, list[Example]] = {}

    # -- identity
    @property
    def version(self) -> str:
        rev = self.cfg.get("revision", "unversioned")
        return f"{self.cfg['dataset']}@{rev[:10]}+{self.template_id}"

    @property
    def languages(self) -> dict[str, str]:
        return self.cfg["languages"]

    def dataset_code(self, language: str) -> str:
        if language not in self.languages:
            raise UnsupportedLanguage(f"{self.name} does not cover {language!r}")
        return self.languages[language]

    def protocol(self) -> dict[str, Any]:
        """Everything about *how* this benchmark is run that two runs must share to be
        comparable. Its hash is stored as `config_hash` in every metrics file."""
        return {
            "benchmark": self.name,
            "dataset": self.cfg["dataset"],
            "revision": "local-data-root" if self.data_root else self.cfg.get("revision"),
            "eval_split": self.cfg.get("eval_split"),
            "template_id": self.template_id,
            "instruction": self.instruction,
            "kind": self.kind,
            "scoring": self.scoring,
            "shots": self.shots,
            "fewshot_split": self.cfg.get("fewshot_split") if self.shots else None,
            "seed": self.seed,
            "max_new_tokens": self.cfg.get("max_new_tokens"),
            "primary_metric": self.primary,
        }

    def protocol_hash(self) -> str:
        import json

        return hashlib.sha256(json.dumps(self.protocol(), sort_keys=True).encode()).hexdigest()[:12]

    # -- data
    def _load(self, language: str) -> list[Example]:
        raise NotImplementedError

    def load(self, language: str, limit: int | None = None) -> list[Example]:
        """Examples for one language. `limit` takes a seeded random subset (the same subset for
        every model), never the first N, because several test files are sorted by label."""
        self.dataset_code(language)  # raises UnsupportedLanguage
        if language not in self._cache:
            rows = self._load(language)
            ids = [e.id for e in rows]
            if len(set(ids)) != len(ids):  # paired statistics and `inspect --id` need unique ids
                dup = [i for i, n in Counter(ids).items() if n > 1][:3]
                raise ValueError(f"{self.name}/{language}: example ids are not unique (e.g. {dup})")
            self._cache[language] = rows
        rows = self._cache[language]
        if limit is not None and limit < len(rows):
            keep = sorted(random.Random(f"limit|{self.seed}|{language}").sample(range(len(rows)), limit))
            rows = [rows[i] for i in keep]
        return rows

    # -- evaluation
    def request(self, ex: Example) -> Request:
        raise NotImplementedError

    def score(self, ex: Example, req: Request, resp: Any) -> dict[str, Any]:
        """Return: prediction, correct (bool|None), value (0-100 per-example metric),
        raw_output (str), note (str), warnings (list[str]), detail (dict)."""
        raise NotImplementedError

    def summarize(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        """-> {n, primary, metrics{name: value}, groups{name: {n, value}}, extras{...}}"""
        raise NotImplementedError


class ChoiceBenchmark(Benchmark):
    """Tasks scored by comparing the log-likelihood of a fixed set of answer strings
    (letters or label words). No parsing step, so no parse failures."""

    kind = "choice"
    report_macro_f1 = False
    class_labels: tuple[str, ...] = ()

    def score(self, ex, req, resp):
        lps = resp.logprobs
        k = max(range(len(lps)), key=lps.__getitem__)
        pred = req.choices[k]
        shown = "  ".join(f"{c}={lp:.2f}" for c, lp in zip(req.choices, lps, strict=True))
        correct = pred == ex.reference
        # Probability the model puts on *any* valid answer. If it is low the model wanted to say
        # something else (e.g. "The answer is..."), and the argmax over the options is less
        # trustworthy. Surfaced so a base/SFT difference in answer formatting cannot hide in accuracy.
        mass = sum(math.exp(x) for x in lps)
        warnings = ([f"only {100 * mass:.0f}% of the probability is on the valid answers"]
                    if mass < LOW_OPTION_MASS else [])
        return {
            "prediction": pred,
            "correct": correct,
            "value": 100.0 if correct else 0.0,
            "raw_output": f"(not generated) log P(answer | prompt): {shown}",
            "note": (f"argmax over answer log-likelihoods = {pred!r}; reference = "
                     f"{ex.reference!r}; {'correct' if correct else 'incorrect'} -> contributes "
                     f"{100.0 if correct else 0.0:.0f} to accuracy"),
            "warnings": warnings,
            "detail": {"logprobs": dict(zip(req.choices, [round(x, 4) for x in lps], strict=True)),
                       "option_mass": round(mass, 4)},
        }

    def summarize(self, records):
        refs = [r["reference"] for r in records]
        preds = [r["prediction"] for r in records]
        metrics = {"accuracy": accuracy([r["correct"] for r in records])}
        extras: dict[str, Any] = {}
        labels = list(self.class_labels) or sorted(set(refs))
        counts = Counter(refs)
        extras["chance"] = 100.0 / len(labels)
        extras["majority_class_rate"] = 100.0 * max(counts.values()) / len(refs)
        extras["prediction_distribution"] = dict(Counter(preds))
        masses = [r["detail"]["option_mass"] for r in records]
        extras["mean_option_mass"] = 100.0 * sum(masses) / len(masses)
        extras["share_low_option_mass"] = 100.0 * sum(m < LOW_OPTION_MASS for m in masses) / len(masses)
        if self.report_macro_f1:
            prf = per_class_prf(refs, preds, labels)
            metrics["macro_f1"] = macro_f1(refs, preds, labels)
            extras["per_class"] = prf
        groups: dict[str, dict[str, float]] = {}
        for g in sorted({r["group"] for r in records if r.get("group")}):
            sub = [r for r in records if r.get("group") == g]
            groups[g] = {"n": len(sub), "value": accuracy([r["correct"] for r in sub])}
        if self.report_macro_f1:  # classification tasks: per-class recall is the category view
            groups = {c: {"n": v["support"], "value": v["recall"]}
                      for c, v in extras["per_class"].items() if v["support"]}
        return {"n": len(records), "primary": metrics[self.primary], "metrics": metrics,
                "groups": groups, "extras": extras}
