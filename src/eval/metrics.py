"""Metric implementations. Pure functions, no model or dataset access, all unit-tested.

Convention: every reported metric is on a 0-100 scale and higher is better, so a positive
(candidate - baseline) difference always means the candidate improved.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence

import numpy as np

# ----------------------------------------------------------------------------- classification


def accuracy(correct: Sequence[bool]) -> float:
    return 100.0 * sum(bool(c) for c in correct) / len(correct) if correct else float("nan")


def per_class_prf(
    y_true: Sequence[str], y_pred: Sequence[str | None], labels: Sequence[str]
) -> dict[str, dict[str, float]]:
    """Precision/recall/F1/support per label. A None prediction (unparseable) is never a hit:
    it counts as a false negative for the true class and as a false positive for nothing."""
    out: dict[str, dict[str, float]] = {}
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(y_true, y_pred, strict=True))
        fp = sum(t != label and p == label for t, p in zip(y_true, y_pred, strict=True))
        fn = sum(t == label and p != label for t, p in zip(y_true, y_pred, strict=True))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[label] = {
            "precision": 100 * prec,
            "recall": 100 * rec,
            "f1": 100 * f1,
            "support": tp + fn,
        }
    return out


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str | None], labels: Sequence[str]) -> float:
    """Unweighted mean of per-class F1 over `labels` (classes with no support still count)."""
    prf = per_class_prf(y_true, y_pred, labels)
    return sum(v["f1"] for v in prf.values()) / len(labels)


# ----------------------------------------------------------------------------- translation


def chrf_pp(hyps: Sequence[str], refs: Sequence[str]) -> float:
    """Corpus-level chrF++ (character n-grams up to 6, word n-grams up to 2, beta=2)."""
    from sacrebleu.metrics import CHRF

    return CHRF(word_order=2).corpus_score(list(hyps), [list(refs)]).score


def sentence_chrf_pp(hyp: str, ref: str) -> float:
    from sacrebleu.metrics import CHRF

    return CHRF(word_order=2).sentence_score(hyp, [ref]).score


def chrf_sentence_stats(hyp: str, ref: str) -> np.ndarray:
    """Sufficient statistics (n-gram match/hypothesis/reference counts) of one sentence pair.
    Statistics add up across sentences, and `chrf_from_stats` of their sum is exactly the corpus
    chrF++, which is what lets a bootstrap resample sentences and recompute the *corpus* score.
    Uses sacrebleu's internal statistics methods (as its own significance tests do); a unit test
    pins the equivalence so a sacrebleu change that breaks it fails loudly."""
    from sacrebleu.metrics import CHRF

    return np.asarray(CHRF(word_order=2)._extract_corpus_statistics([hyp], [[ref]])[0], dtype=float)


def chrf_from_stats(stats: Sequence[float]) -> float:
    from sacrebleu.metrics import CHRF

    return CHRF(word_order=2)._compute_score_from_stats(list(stats)).score


def bleu(hyps: Sequence[str], refs: Sequence[str]) -> float:
    """Corpus BLEU with sacrebleu defaults (13a tokenisation). Poorly suited to non-Latin
    scripts and agglutinative languages: read it next to chrF++, not instead of it."""
    from sacrebleu.metrics import BLEU

    return BLEU().corpus_score(list(hyps), [list(refs)]).score


def spbleu(hyps: Sequence[str], refs: Sequence[str]) -> float | None:
    """BLEU on the FLORES-200 SentencePiece tokenisation (the FLORES convention). Returns None
    if the tokeniser model cannot be fetched (needs `sentencepiece` and network on first use)."""
    try:
        from sacrebleu.metrics import BLEU

        return BLEU(tokenize="flores200").corpus_score(list(hyps), [list(refs)]).score
    except Exception:  # noqa: BLE001 - optional metric; absence is reported, not hidden
        return None


def metric_signatures() -> dict[str, str]:
    """sacreBLEU signatures (tokeniser, smoothing, version): record them with every score."""
    import sacrebleu
    from sacrebleu.metrics import BLEU, CHRF

    out = {"sacrebleu": sacrebleu.__version__}
    for name, metric in (("chrf++", CHRF(word_order=2)), ("bleu", BLEU())):
        metric.corpus_score(["a"], [["a"]])  # signatures need the reference count, learned here
        out[name] = str(metric.get_signature())
    return out


# ----------------------------------------------------------------------------- maths answers

_NUM = r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?"
_CUE = re.compile(
    r"(?:final\s+answer|answer\s+is|answer)\s*(?:is|:|=|-)?\s*[:=]?\s*\$?\s*(" + _NUM + ")",
    re.IGNORECASE,
)


def extract_final_number(text: str) -> tuple[float | None, str]:
    """Final numeric answer of a generated solution.

    Order: the last 'answer is X' / 'Answer: X' cue; otherwise the last number in the text.
    Thousands separators (1,234) are removed. Returns (value, how) with how in
    {"cue", "last_number", "none"}.
    """
    cues = _CUE.findall(text)
    if cues:
        return float(cues[-1].replace(",", "")), "cue"
    nums = re.findall(_NUM, text)
    if nums:
        return float(nums[-1].replace(",", "")), "last_number"
    return None, "none"


def numbers_match(pred: float | None, gold: float, tol: float = 1e-6) -> bool:
    return pred is not None and abs(pred - gold) <= tol


# ----------------------------------------------------------------------------- slot filling


def parse_slots(seq: str, colon_safe: bool = False) -> list[tuple[str, str]]:
    """Parse 'LABEL: value $$ LABEL: value' into (label, value) pairs.

    colon_safe=False reproduces the official INJONGO/XTREME-UP `span_f1` parser, which splits on
    every ':' and silently drops any pair whose value contains a colon (e.g. 'TIME: 6:30 a.m.').
    colon_safe=True splits on the first ':' only, so those pairs are kept.
    """
    pairs = []
    for part in (p.strip() for p in seq.split(" $$ ")):
        bits = part.split(":", 1) if colon_safe else part.split(":")
        if len(bits) != 2:
            continue
        pairs.append((bits[0].strip(), bits[1].strip()))
    return pairs


def slot_counts(
    gold: str, pred: str, colon_safe: bool = False
) -> tuple[int, int, int, dict[str, list[int]]]:
    """(tp, fp, fn, per_label[label]=[tp, fp, fn]) for one example, multiset matching."""
    gold_pairs = parse_slots(gold, colon_safe)
    per: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    tp = fp = 0
    for pair in parse_slots(pred, colon_safe):
        if pair in gold_pairs:
            gold_pairs.remove(pair)
            tp += 1
            per[pair[0]][0] += 1
        else:
            fp += 1
            per[pair[0]][1] += 1
    for label, _ in gold_pairs:
        per[label][2] += 1
    return tp, fp, len(gold_pairs), dict(per)


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    """Micro F1 (0-100). Defined as 0 when there is nothing to find and nothing predicted."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 100 * 2 * p * r / (p + r) if p + r else 0.0


# ----------------------------------------------------------------------------- statistics


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict[str, float]:
    """Exact two-sided McNemar test on paired binary outcomes (baseline a, candidate b)."""
    only_b = sum((not a) and b for a, b in zip(a_correct, b_correct, strict=True))
    only_a = sum(a and (not b) for a, b in zip(a_correct, b_correct, strict=True))
    n = only_a + only_b
    if n == 0:
        return {"only_baseline": 0, "only_candidate": 0, "p": 1.0}
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return {"only_baseline": only_a, "only_candidate": only_b, "p": min(1.0, 2 * tail)}


def paired_bootstrap_stats(
    per_language: dict[str, tuple[np.ndarray, np.ndarray]],
    score: Callable[[np.ndarray], float],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap of the difference in a *corpus-level* score (candidate - baseline).

    Each language maps to (A, B): per-example sufficient-statistic matrices (n x k) for baseline
    and candidate, aligned by example. `score` turns a summed row into the metric (mean of
    values, pooled-count F1, corpus chrF++), so the interval is for the same quantity that is
    reported, not for a mean of per-example scores. Each resample draws the same examples for both
    systems, languages are resampled independently, and the overall statistic is the
    macro-average over languages, as overall scores are. It captures test-set sampling noise
    only, not training-run (seed) variance.
    """
    rng = np.random.default_rng(seed)
    deltas = np.zeros(n_boot)
    observed = 0.0
    for A, B in per_language.values():
        A, B = np.asarray(A, float), np.asarray(B, float)
        n = len(A)
        observed += score(B.sum(0)) - score(A.sum(0))
        idx = rng.integers(0, n, size=(n_boot, n))
        for start in range(0, n_boot, 250):          # chunked: (chunk, n, k) must stay small
            sl = idx[start : start + 250]
            sa, sb = A[sl].sum(axis=1), B[sl].sum(axis=1)
            deltas[start : start + len(sl)] += [score(b) - score(a) for a, b in zip(sa, sb)]
    deltas /= len(per_language)
    observed /= len(per_language)
    lo, hi = np.quantile(deltas, [alpha / 2, 1 - alpha / 2])
    # Two-sided bootstrap p: how often the resampled difference falls on the other side of zero,
    # with the add-one correction so the smallest value is 2/(n_boot+1), never an impossible 0.
    k = min(int((deltas <= 0).sum()), int((deltas >= 0).sum()))
    p = 2 * (k + 1) / (n_boot + 1)
    return {"delta": observed, "ci_low": float(lo), "ci_high": float(hi), "p_boot": float(min(1.0, p))}


def mean_score(s: np.ndarray) -> float:
    """Score for statistics rows of the form [sum of per-example values, count]."""
    return float(s[0] / s[1])


def paired_bootstrap(per_language: dict[str, tuple[np.ndarray, np.ndarray]], n_boot: int = 2000,
                     seed: int = 0, alpha: float = 0.05) -> dict[str, float]:
    """`paired_bootstrap_stats` for metrics that are a plain mean of per-example values (0-100)."""
    stats = {k: (np.column_stack([np.asarray(a, float), np.ones(len(a))]),
                 np.column_stack([np.asarray(b, float), np.ones(len(b))]))
             for k, (a, b) in per_language.items()}
    return paired_bootstrap_stats(stats, mean_score, n_boot, seed, alpha)


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI for the mean of `values`."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def relative_change(baseline: float, candidate: float) -> float | None:
    """(candidate - baseline) / baseline in percent, or None when it is not meaningful
    (baseline is zero or either value is missing/NaN)."""
    if baseline is None or candidate is None or math.isnan(baseline) or math.isnan(candidate):
        return None
    if baseline == 0:
        return None
    return 100.0 * (candidate - baseline) / abs(baseline)


def label_counts(labels: Sequence[str]) -> dict[str, int]:
    return dict(Counter(labels))
