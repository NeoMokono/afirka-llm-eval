import math

import numpy as np
import pytest

from eval import metrics as M


def test_accuracy():
    assert M.accuracy([True, False, True, True]) == 75.0
    assert math.isnan(M.accuracy([]))


def test_macro_f1_and_per_class_handle_unparsed_predictions():
    y = ["a", "a", "b", "b"]
    p = ["a", None, "b", "a"]  # None = unparseable: never a hit, never a false positive
    prf = M.per_class_prf(y, p, ["a", "b"])
    assert prf["a"]["recall"] == 50.0 and prf["a"]["precision"] == pytest.approx(100 * 1 / 2)
    assert prf["b"]["recall"] == 50.0 and prf["b"]["precision"] == 100.0
    assert M.macro_f1(y, p, ["a", "b"]) == pytest.approx((2 * 0.5 * 0.5 / 1.0 * 100 + 2 * 1.0 * 0.5 / 1.5 * 100) / 2)


def test_macro_f1_counts_classes_without_support_as_zero():
    # a label never seen in the gold nor predicted still lowers the macro average
    assert M.macro_f1(["a", "a"], ["a", "a"], ["a", "b"]) == 50.0


def test_chrf_and_bleu_identity_and_difference():
    refs = ["the cat sat on the mat", "a dog barked loudly"]
    assert M.chrf_pp(refs, refs) == pytest.approx(100.0)
    assert M.bleu(refs, refs) == pytest.approx(100.0)
    assert M.chrf_pp(["xx yy"], ["the cat sat"]) < 20
    assert M.sentence_chrf_pp("", "reference") == 0.0
    assert M.chrf_pp(["cats sat"], ["cat sat"]) > M.chrf_pp(["dogs ran"], ["cat sat"])


def test_metric_signatures_name_the_chrf_variant():
    sig = M.metric_signatures()
    assert "nw:2" in sig["chrf++"]            # word order 2 = chrF++, not plain chrF
    assert "tok:13a" in sig["bleu"]


@pytest.mark.parametrize("text,expected,how", [
    ("Step 1... so the answer is 18.", 18.0, "cue"),
    ("Answer: $1,234", 1234.0, "cue"),
    ("The final answer is -7", -7.0, "cue"),
    ("first 5 then 9 and finally 12", 12.0, "last_number"),
    ("The answer is 3, wait, actually the answer is 4.5", 4.5, "cue"),
    ("no digits here", None, "none"),
    ("Impendulo ithi 11", 11.0, "last_number"),     # native-language cue falls back to last number
])
def test_extract_final_number(text, expected, how):
    value, got = M.extract_final_number(text)
    assert value == expected and got == how


def test_numbers_match():
    assert M.numbers_match(18.0, 18) and not M.numbers_match(18.1, 18) and not M.numbers_match(None, 0)


def test_parse_slots_official_drops_values_with_colons_but_colon_safe_keeps_them():
    s = "TIME: 6:30 a.m. $$ DATE: tomorrow"
    assert M.parse_slots(s) == [("DATE", "tomorrow")]                      # official behaviour
    assert M.parse_slots(s, colon_safe=True) == [("TIME", "6:30 a.m."), ("DATE", "tomorrow")]
    assert M.parse_slots("") == [] and M.parse_slots("$$") == []


def test_slot_counts_multiset_and_per_label():
    gold = "A: x $$ A: x $$ B: y"
    pred = "A: x $$ B: z $$ C: w"
    tp, fp, fn, per = M.slot_counts(gold, pred)
    assert (tp, fp, fn) == (1, 2, 2)        # one A:x matched; B:z and C:w wrong; A:x and B:y missed
    assert per["A"] == [1, 0, 1] and per["B"] == [0, 1, 1] and per["C"] == [0, 1, 0]


def test_f1_from_counts():
    assert M.f1_from_counts(2, 0, 0) == 100.0
    assert M.f1_from_counts(0, 0, 0) == 0.0
    assert M.f1_from_counts(1, 1, 1) == pytest.approx(50.0)


def test_mcnemar_exact_known_values():
    a = [True] * 10 + [False] * 5
    b = [True] * 10 + [True] * 5      # candidate fixes 5, breaks 0
    r = M.mcnemar_exact(a, b)
    assert (r["only_baseline"], r["only_candidate"]) == (0, 5)
    assert r["p"] == pytest.approx(2 * (1 / 32))   # exact two-sided binomial, n=5, k=0
    assert M.mcnemar_exact([True, False], [True, False])["p"] == 1.0


def test_paired_bootstrap_detects_a_clear_gain_and_not_noise():
    rng = np.random.default_rng(0)
    base = (rng.random(400) < 0.5).astype(float) * 100
    better = np.maximum(base, (rng.random(400) < 0.3).astype(float) * 100)   # strictly >= baseline
    r = M.paired_bootstrap({"x": (base, better)}, n_boot=500)
    assert r["delta"] > 0 and r["ci_low"] > 0 and r["p_boot"] < 0.05
    assert r["p_boot"] >= 2 / 501                      # never an impossible p = 0
    same = M.paired_bootstrap({"x": (base, base.copy())}, n_boot=200)
    assert same["delta"] == 0 and same["ci_low"] <= 0 <= same["ci_high"]


def test_paired_bootstrap_is_a_macro_average_over_languages():
    a = {"big": (np.zeros(1000), np.zeros(1000) + 10), "small": (np.zeros(10), np.zeros(10))}
    # big +10, small 0 -> macro-average +5 regardless of sizes
    assert M.paired_bootstrap(a, n_boot=50)["delta"] == pytest.approx(5.0)


def test_relative_change_is_none_when_not_meaningful():
    assert M.relative_change(50, 60) == pytest.approx(20.0)
    assert M.relative_change(50, 40) == pytest.approx(-20.0)
    assert M.relative_change(0, 10) is None
    assert M.relative_change(float("nan"), 10) is None


def test_chrf_sentence_statistics_add_up_to_the_corpus_score():
    """The bootstrap relies on sacrebleu's per-sentence statistics being additive; if a sacrebleu
    release changes that, this fails instead of the confidence intervals quietly going wrong."""
    hyps = ["the cat sat down", "a b c", "completely different words here", ""]
    refs = ["the cat sat on the mat", "a b d", "nothing alike at all", "something"]
    total = sum(M.chrf_sentence_stats(h, r) for h, r in zip(hyps, refs, strict=True))
    assert M.chrf_from_stats(total) == pytest.approx(M.chrf_pp(hyps, refs))


def test_paired_bootstrap_stats_reports_the_corpus_level_difference():
    rng = np.random.default_rng(1)
    n = 300
    gold = rng.integers(1, 4, n)                                  # gold pairs per example
    a_tp = (rng.random(n) < 0.3) * gold
    b_tp = (rng.random(n) < 0.6) * gold
    A = np.column_stack([a_tp, 0.5 * a_tp, gold - a_tp])          # tp, fp, fn
    B = np.column_stack([b_tp, 0.5 * b_tp, gold - b_tp])
    f1 = lambda s: M.f1_from_counts(*s)                           # noqa: E731
    r = M.paired_bootstrap_stats({"x": (A, B)}, f1, n_boot=400)
    assert r["delta"] == pytest.approx(f1(B.sum(0)) - f1(A.sum(0)))   # pooled, not a mean of per-example F1s
    assert r["ci_low"] < r["delta"] < r["ci_high"] and r["ci_low"] > 0
