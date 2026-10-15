"""Each adapter against synthetic fixtures in the real file layouts: loading, prompt rendering,
few-shot hygiene, scoring decisions and summaries."""

import pytest

from eval.benchmarks import BENCHMARK_NAMES, UnsupportedLanguage, get_benchmark
from eval.data import DataUnavailable
from eval.models import Generation, Scored


def get(name, bench_cfg, data_root, shots=None, seed=0):
    return get_benchmark(name, bench_cfg, data_root, shots, seed)


def scored(b, ex, req, pick=0, say="The answer is 4"):
    if b.kind == "choice":
        lps = [-9.0] * len(req.choices)
        lps[pick] = -0.2
        return b.score(ex, req, Scored(lps, req.prompt))
    return b.score(ex, req, Generation(say, req.prompt, 5))


def test_every_registered_benchmark_has_a_config_entry(bench_cfg):
    assert set(BENCHMARK_NAMES) <= set(bench_cfg)


@pytest.mark.parametrize("name", BENCHMARK_NAMES)
def test_load_render_score_summarize(name, bench_cfg, data_root):
    b = get(name, bench_cfg, data_root)
    exs = b.load("zul")
    assert exs and all(e.language == "zul" for e in exs)
    ex = exs[0]
    req = b.request(ex)
    assert req.prompt and (req.choices or req.max_new_tokens > 0)
    recs = []
    for e in exs:
        r = b.request(e)
        s = scored(b, e, r)
        assert {"prediction", "correct", "value", "raw_output", "note", "warnings", "detail"} <= set(s)
        recs.append({"reference": e.reference, "group": e.group, **s})
    summary = b.summarize(recs)
    assert summary["n"] == len(exs) and 0 <= summary["primary"] <= 100
    assert b.primary in summary["metrics"] and summary["primary"] == summary["metrics"][b.primary]


def test_unsupported_language_and_missing_file_are_distinct(bench_cfg, data_root):
    b = get("afrimmlu", bench_cfg, data_root)
    with pytest.raises(UnsupportedLanguage):
        b.load("xyz")                       # not in the benchmark's language map
    with pytest.raises(DataUnavailable):   # declared by SIB-200, but the data file is not there
        get("sib200", bench_cfg, data_root).load("nso")


def test_limit_is_a_seeded_subset_not_the_first_n(bench_cfg, data_root):
    b = get("sib200", bench_cfg, data_root)
    full = [e.id for e in b.load("zul")]
    sub1 = [e.id for e in b.load("zul", 5)]
    assert sub1 == [e.id for e in get("sib200", bench_cfg, data_root).load("zul", 5)]
    assert sub1 != full[:5] and set(sub1) <= set(full) and len(sub1) == 5
    assert [e.id for e in get("sib200", bench_cfg, data_root, seed=1).load("zul", 5)] != sub1


def test_afrimmlu_csv_parsing_and_prompt(bench_cfg, data_root):
    b = get("afrimmlu", bench_cfg, data_root)
    first = b.load("zul")[0]
    assert "\n" in first.inputs["question"] and '"quoted"' in first.inputs["question"]
    assert len(b.load("zul")) == 8          # rows, not lines: the embedded newline must not split a row
    req = b.request(first)
    assert req.choices == ["A", "B", "C", "D"] and req.prompt.rstrip().endswith("Answer:")
    assert "A. c0a" in req.prompt and "international law" in req.prompt
    assert first.reference == "A"
    s = scored(b, first, req, pick=0)
    assert s["correct"] is True and s["prediction"] == "A" and "contributes 100" in s["note"]
    assert scored(b, first, req, pick=2)["correct"] is False


def test_afrimmlu_fewshot_uses_dev_questions_of_the_same_subject(bench_cfg, data_root):
    b = get("afrimmlu", bench_cfg, data_root, shots=2)
    ex = next(e for e in b.load("zul") if e.group == "global_facts")
    prompt = b.request(ex).prompt
    assert prompt.count("Dev question") == 2 and prompt.count("Answer:") == 3
    assert ex.inputs["question"] in prompt and prompt.rstrip().endswith("Answer:")
    with pytest.raises(ValueError):
        get("afrimmlu", bench_cfg, data_root, shots=6)       # more shots than supported


def test_afrixnli_labels_and_macro_f1(bench_cfg, data_root):
    b = get("afrixnli", bench_cfg, data_root)
    exs = b.load("zul")
    assert [e.reference for e in exs[:3]] == ["entailment", "neutral", "contradiction"]
    recs = [{"reference": e.reference, "group": None, **scored(b, e, b.request(e), pick=0)} for e in exs]
    s = b.summarize(recs)
    assert s["metrics"]["accuracy"] == pytest.approx(100 / 3)          # always "entailment"
    assert s["metrics"]["macro_f1"] < s["metrics"]["accuracy"]          # macro-F1 punishes the constant
    assert s["extras"]["per_class"]["entailment"]["recall"] == 100.0
    assert s["groups"]["neutral"]["value"] == 0.0                       # per-class recall as category view
    assert s["extras"]["majority_class_rate"] == pytest.approx(100 / 3)


def test_fewshot_selection_is_deterministic_and_never_includes_the_eval_example(bench_cfg, data_root):
    b = get("afrixnli", bench_cfg, data_root, shots=3, seed=7)
    ex = b.load("zul")[0]
    p1, p2 = b.request(ex).prompt, get("afrixnli", bench_cfg, data_root, shots=3, seed=7).request(ex).prompt
    assert p1 == p2 and p1.count("Dev premise") == 3 and "Premise 0\n" in p1
    assert "Dev premise" not in get("afrixnli", bench_cfg, data_root, shots=0).request(ex).prompt


def test_belebele_is_zero_shot_only(bench_cfg, data_root):
    with pytest.raises(ValueError):
        get("belebele", bench_cfg, data_root, shots=1)
    b = get("belebele", bench_cfg, data_root)
    ex = b.load("zul")[1]
    assert ex.reference == "B"
    p = b.request(ex).prompt
    assert "Passage 0." in p and "(A) one" in p and p.rstrip().endswith("Answer:")


def test_sib200_prompt_lists_the_declared_categories(bench_cfg, data_root):
    b = get("sib200", bench_cfg, data_root)
    ex = b.load("zul")[0]
    req = b.request(ex)
    assert req.choices == bench_cfg["sib200"]["labels"] and ex.reference == "science/technology"
    assert all(c in req.prompt for c in req.choices)


def test_flores_directions_languages_and_scoring(bench_cfg, data_root):
    en2x = get("flores200_en2x", bench_cfg, data_root)
    x2en = get("flores200_x2en", bench_cfg, data_root)
    a, b = en2x.load("zul")[0], x2en.load("zul")[0]
    assert a.inputs["source"].startswith("eng") and a.reference.startswith("tgt")
    assert b.inputs["source"].startswith("tgt") and b.reference.startswith("eng")
    req = en2x.request(a)
    assert "from English to Zulu" in req.prompt and req.prompt.rstrip().endswith("Zulu:")
    perfect = en2x.score(a, req, Generation("Zulu: " + a.reference + "\n", req.prompt, 4))
    assert perfect["prediction"] == a.reference and perfect["value"] == pytest.approx(100.0)
    assert perfect["correct"] is None                         # continuous metric, no right/wrong
    chatty = en2x.score(a, req, Generation("Sure!\n" + a.reference, req.prompt, 4))
    assert any("multi-line" in w for w in chatty["warnings"])
    assert en2x.score(a, req, Generation("", req.prompt, 0))["warnings"] == ["empty output"]
    wrong_label = x2en.score(b, x2en.request(b), Generation("Zulu: " + b.reference, "p", 4))
    assert any("language label 'Zulu:'" in w for w in wrong_label["warnings"])   # kept, flagged
    assert wrong_label["prediction"].startswith("Zulu:")                       # score not altered
    recs = [{"prediction": a.reference, "reference": a.reference, "group": None}] * 3
    s = en2x.summarize(recs)
    assert s["metrics"]["chrf++"] == pytest.approx(100.0) and s["primary"] == s["metrics"]["chrf++"]
    with pytest.raises(UnsupportedLanguage):
        en2x.load("eng")                                      # English->English is not a task
    assert len(en2x.load("zul")) == 6


def test_flores_fewshot_comes_from_dev(bench_cfg, data_root):
    b = get("flores200_en2x", bench_cfg, data_root, shots=2)
    req = b.request(b.load("zul")[0])
    assert req.prompt.count("dev sentence") == 4              # 2 shots x (source + target)


def test_afrimgsm_extraction_and_fewshot(bench_cfg, data_root):
    b = get("afrimgsm", bench_cfg, data_root)               # default: 8 shots from dev
    ex = b.load("zul")[1]                                    # "What is 2+2?" -> 4
    req = b.request(ex)
    assert req.prompt.count("Question:") == 9 and "The answer is" in req.prompt
    assert req.max_new_tokens == 512 and req.stop == ("\nQuestion:",)
    ok = b.score(ex, req, Generation("2+2 is four. The answer is 4.", req.prompt, 9))
    assert ok["correct"] is True and ok["warnings"] == []
    fallback = b.score(ex, req, Generation("so it is 4", req.prompt, 4))
    assert fallback["correct"] is True and "last number" in fallback["warnings"][0]
    none = b.score(ex, req, Generation("no idea", req.prompt, 2))
    assert none["correct"] is False and "parse failure" in none["warnings"][0]
    cut = b.score(ex, req, Generation("The answer is 4", req.prompt, 512, truncated=True))
    assert any("max_new_tokens" in w for w in cut["warnings"])
    zero = get("afrimgsm", bench_cfg, data_root, shots=0).request(ex)
    assert zero.prompt.count("Question:") == 1


def test_injongo_intent_extraction_rules(bench_cfg, data_root):
    b = get("injongo_intent", bench_cfg, data_root)
    ex = b.load("zul")[0]                                    # intent "alarm"
    req = b.request(ex)
    cases = {"alarm": ("alarm", True), "Output: Alarm.": ("alarm", True),
             "The intent is alarm": ("alarm", True),
             "bill_balance": ("bill_balance", False),         # exact match to a different intent
             "balance": ("balance", False),
             "I think alarm or weather": (None, False),       # ambiguous
             "something else": (None, False)}
    for text, (pred, correct) in cases.items():
        s = b.score(ex, req, Generation(text, req.prompt, 3))
        assert (s["prediction"], s["correct"]) == (pred, correct), text
    assert "parse failure" in b.score(ex, req, Generation("zzz", req.prompt, 1))["warnings"][0]
    # 'balance' must not be found inside 'bill_balance' (whole-token matching)
    assert b._extract("bill_balance") == ("bill_balance", "exact")
    assert b._extract("the bill_balance one") == ("bill_balance", "contained")


def test_injongo_slots_official_scoring_and_diagnostics(bench_cfg, data_root):
    b = get("injongo_slots", bench_cfg, data_root, shots=0)
    ex = next(e for e in b.load("zul") if e.reference)       # gold "TIME: 6:30 $$ DATE: today"
    req = b.request(ex)
    perfect = b.score(ex, req, Generation("TIME: 6:30 $$ DATE: today", req.prompt, 9))
    # official parser drops the colon-containing TIME pair on both sides; DATE still matches
    assert perfect["detail"]["tp"] == 1 and perfect["detail"]["tp_safe"] == 2
    assert perfect["correct"] is True and perfect["value"] == 100.0
    nospaces = b.score(ex, req, Generation("Output: TIME: 6:30$$DATE: today", req.prompt, 9))
    assert nospaces["detail"]["tp_safe"] == 2                # '$$' spacing is normalised
    vocab = b.score(ex, req, Generation("LOC: Uganda $$ DATE: today", req.prompt, 9))
    assert vocab["detail"]["n_unknown_label"] == 1 and any("outside the 23" in w for w in vocab["warnings"])
    no_gold = next(e for e in b.load("zul") if not e.reference)
    garbage = b.score(no_gold, req, Generation("hmm", req.prompt, 1))
    assert garbage["correct"] is False and garbage["value"] == 0.0       # not an exact match...
    assert (garbage["detail"]["fp"], garbage["detail"]["fn"]) == (0, 0)  # ...but no F1 penalty (official)
    assert b.score(no_gold, req, Generation("$$", req.prompt, 1))["correct"] is True   # explicit 'no entities'
    multi = b.score(ex, req, Generation("DATE: today\nTIME: 6:30", req.prompt, 9))
    assert any("multi-line" in w for w in multi["warnings"])
    recs = [{"group": None, "reference": ex.reference, **perfect}]
    s = b.summarize(recs)
    assert s["metrics"]["slot_f1"] == 100.0 and s["metrics"]["slot_f1_colon_safe"] == 100.0
    assert s["extras"]["gold_pairs_official"] == 1 and s["extras"]["gold_pairs_colon_safe"] == 2
    assert s["groups"]["DATE"]["value"] == 100.0


def test_injongo_english_fewshot_excludes_every_test_utterance(bench_cfg, data_root):
    """The real eng/train file contains all eng/test texts; shots must not be drawn from them."""
    b = get("injongo_intent", bench_cfg, data_root, shots=4)
    exs = b.load("eng")
    test_texts = {e.inputs["text"] for e in exs}
    for ex in exs[:3]:
        pool = b._shot_pool("eng")
        assert pool and not ({p.inputs["text"] for p in pool} & test_texts)
        shots = [s.inputs["text"] for s in b._shots(ex)]
        assert shots and not (set(shots) & test_texts)
    assert "original_utterance" in exs[0].inputs            # eng keeps the original-language field


def test_malformed_rows_fail_loudly(bench_cfg, data_root, tmp_path):
    import shutil
    root = tmp_path / "bad"
    shutil.copytree(data_root, root)
    f = root / "masakhane__afrixnli" / "data" / "zul" / "test.tsv"
    f.write_text("premise\thypothesis\tlabel\nP\tH\t7\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad label"):
        get("afrixnli", bench_cfg, root).load("zul")


def test_injongo_ids_are_unique_although_the_datasets_example_id_is_not(bench_cfg, data_root):
    """In the real data every non-eng language has 16 distinct example_ids over 640 rows."""
    exs = get("injongo_intent", bench_cfg, data_root).load("zul")
    assert len({e.id for e in exs}) == len(exs) == 8
    assert len({e.inputs["source_example_id"] for e in exs}) == 4        # the source ids repeat


def test_duplicate_example_ids_are_rejected(bench_cfg, data_root, monkeypatch):
    b = get("sib200", bench_cfg, data_root)
    first = b._load("zul")[0]
    monkeypatch.setattr(b, "_load", lambda lang: [first, first])
    with pytest.raises(ValueError, match="not unique"):
        b.load("zul")


@pytest.mark.parametrize("name", BENCHMARK_NAMES)
def test_every_benchmark_has_unique_ids_on_the_fixtures(name, bench_cfg, data_root):
    ids = [e.id for e in get(name, bench_cfg, data_root).load("zul")]
    assert len(ids) == len(set(ids))
