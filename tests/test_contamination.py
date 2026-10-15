import json

from eval.benchmarks import get_benchmark
from eval.contamination import example_texts, find_overlaps, main, tokens


def write_train(tmp_path, texts):
    d = tmp_path / "train"
    d.mkdir()
    with open(d / "a-00000.jsonl", "w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps({"messages": [{"role": "user", "content": "Translate."},
                                             {"role": "assistant", "content": t}]}) + "\n")
    return d


def test_flags_shared_ngram_and_short_phrases_but_not_near_misses(tmp_path):
    shared = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
    test = {"hit": [tokens(shared)],
            "near": [tokens("one two three four five six seven eight nine ten eleven twelve ZZZ")],
            "short": [tokens("a short exact text here today")],      # 6 tokens: below the n-gram size
            "short_miss": [tokens("a short exact text here tomorrow")],
            "tiny": [tokens("too short")],                           # below MIN_TOKENS: never matched
            "miss": [tokens("totally different words " * 6)]}
    d = write_train(tmp_path, ["prefix " + shared + " suffix", "see: a short exact text here today, ok?",
                               "too short", "unrelated"])
    flagged = find_overlaps(test, [d], 13)
    assert set(flagged) == {"hit", "short"}                  # 13th token differs: 'near' is not flagged
    assert flagged["hit"]["kind"] == "13-gram" and flagged["short"]["kind"] == "short phrase"


def test_ngram_size_is_respected(tmp_path):
    d = write_train(tmp_path, ["alpha beta gamma delta epsilon zeta"])
    test = {"x": [tokens("alpha beta gamma delta epsilon eta")]}
    assert not find_overlaps(test, [d], 7)                    # 6 tokens: short phrase, differs at the end
    assert set(find_overlaps(test, [d], 5)) == {"x"}          # 5-gram window "alpha beta gamma delta epsilon"


def test_example_texts_skips_labels_and_collects_lists():
    t = example_texts({"question": "what is the capital city of france", "choices": ["Paris is it", "no", "x y z w"],
                       "subject": "geo"}, "entailment")
    assert t == ["what is the capital city of france"]                  # under 6 tokens: skipped


def test_cli_on_fixture_benchmark_reports_the_flagged_example(tmp_path, data_root, bench_cfg, capsys,
                                                              monkeypatch):
    monkeypatch.setattr("eval.contamination.MIN_TOKENS", 4)   # fixture questions are 4 words long
    import yaml
    cfg = tmp_path / "b.yaml"
    cfg.write_text(yaml.safe_dump({"benchmarks": bench_cfg}))
    b = get_benchmark("afrimmlu", bench_cfg, data_root)
    leaked = b.load("zul")[3].inputs["question"] + " plus some extra words after it"
    d = write_train(tmp_path, [leaked])
    out = tmp_path / "c.json"
    assert main(["--train-data", str(d), "--benchmarks", "afrimmlu", "--languages", "zul", "--ngram", "4",
                 "--benchmarks-config", str(cfg), "--data-root", str(data_root), "--out", str(out)]) == 0
    res = json.loads(out.read_text())["results"]["afrimmlu"]["zul"]
    assert res["n"] == 8 and res["flagged"] == 1 and list(res["examples"]) == ["zul-test-0003"]
    assert "screening only" in capsys.readouterr().out
