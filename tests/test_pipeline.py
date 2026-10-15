"""End to end on fixtures: runner -> result files -> sample report -> inspect -> compare.
The model is a scripted stand-in, so nothing here downloads a model or a dataset."""

import json

import pytest
import yaml

from eval import compare, runner
from eval import inspect as inspect_cli
from eval.results import aggregate, read_json, read_jsonl, select_samples
from tests.conftest import REPO_ROOT, ScriptedModel


@pytest.fixture
def env(tmp_path, data_root, bench_cfg, monkeypatch):
    """A results dir, models.yaml and benchmarks.yaml (cut to fixture languages), with the
    scripted models wired in place of real ones."""
    models = {"base": ScriptedModel("base", pick=0), "sft": ScriptedModel("sft", pick=1),
              "fake": ScriptedModel("fake", synthetic=True)}
    monkeypatch.setattr(runner, "load_model", lambda name, spec: models[name])
    mcfg = tmp_path / "models.yaml"
    mcfg.write_text(yaml.safe_dump({"models": {k: {"type": "mock"} for k in models}}))
    bcfg = tmp_path / "benchmarks.yaml"
    bcfg.write_text(yaml.safe_dump({"benchmarks": bench_cfg}))
    return {"results": tmp_path / "results", "mcfg": mcfg, "bcfg": bcfg, "data": data_root,
            "models": models}


def run(env, models, *extra, run_id="r1"):
    argv = ["--model", *models, "--results-dir", str(env["results"]), "--models-config", str(env["mcfg"]),
            "--benchmarks-config", str(env["bcfg"]), "--data-root", str(env["data"]),
            "--run-id", run_id, *extra]
    return runner.main(argv)


def mdir(env, model, run_id="r1"):
    return env["results"] / run_id / model


def test_end_to_end_one_benchmark_writes_scores_metadata_predictions_and_samples(env):
    assert run(env, ["base"], "--benchmarks", "afrimmlu", "--languages", "zul", "eng") == 0
    d = mdir(env, "base")
    run_json = read_json(d / "run.json")
    assert run_json["status"] == "complete" and run_json["synthetic"] is False
    assert run_json["settings"]["seed"] == 0 and run_json["libraries"]["python"]
    assert run_json["metric_signatures"]["chrf++"].count("nw:2")
    m = read_json(d / "afrimmlu" / "metrics.json")
    assert m["status"] == "complete" and m["higher_is_better"] and m["scale"] == "0-100"
    assert m["benchmark_version"].startswith("masakhane/afrimmlu@")
    assert m["dataset"]["revision"] and m["protocol"]["template_id"] == "afrimmlu-v1"
    assert set(m["per_language"]) == {"zul", "eng"}
    zul = m["per_language"]["zul"]
    assert zul["status"] == "ok" and zul["n"] == 8
    assert zul["groups"].keys() == {"global_facts", "international_law"}        # per-category scores
    assert m["overall"]["n_languages"] == 2 and m["overall"]["n_examples"] == 16
    assert m["overall"]["primary"] == pytest.approx(
        (zul["primary"] + m["per_language"]["eng"]["primary"]) / 2)
    preds = read_jsonl(d / "afrimmlu" / "predictions" / "zul.jsonl")
    required = {"benchmark", "benchmark_version", "id", "language", "rendered_prompt", "inputs",
                "reference", "raw_output", "prediction", "correct", "note", "warnings", "run_id",
                "model_id"}
    assert len(preds) == 8 and required <= set(preds[0])
    assert preds[0]["rendered_prompt"].startswith("<chat>")     # what the model adapter actually saw


def test_sample_report_contains_everything_needed_to_audit_a_score(env):
    run(env, ["base"], "--benchmarks", "afrimmlu", "afrimgsm", "--languages", "zul")
    text = (mdir(env, "base") / "afrimmlu" / "samples.md").read_text(encoding="utf-8")
    for needle in ["afrimmlu-v1", "Template", "Rendered prompt", "Reference", "Raw model output",
                   "Prediction used for scoring", "Scoring explanation", "Warnings", "Input",
                   "masakhane/afrimmlu@"]:
        assert needle in text, needle
    assert text.count("### ") == 5                               # small: 3-5 examples
    assert "correct" in text and "INCORRECT" in text             # both outcomes shown
    gsm = (mdir(env, "base") / "afrimgsm" / "samples.md").read_text(encoding="utf-8")
    assert "The answer is 4" in gsm and "no 'answer is' cue" not in gsm.split("###")[1]


def test_select_samples_mixes_correct_incorrect_and_warned_across_languages():
    recs = [{"id": f"{lang}-{i}", "language": lang, "correct": i % 3 == 0, "value": 0.0,
             "warnings": ["w"] if i == 5 else []} for lang in ("a", "b") for i in range(12)]
    got = select_samples(recs, 5)
    assert len(got) == 5 and {r["language"] for r in got} == {"a", "b"}
    assert any(r["correct"] for r in got) and any(not r["correct"] for r in got)
    assert any(r["warnings"] for r in got)
    assert select_samples(recs, 5) == got                         # deterministic
    mt = [{"id": str(i), "language": "a", "correct": None, "value": float(i), "warnings": []} for i in range(20)]
    assert [r["value"] for r in select_samples(mt, 5)] == [0.0, 5.0, 10.0, 14.0, 19.0]   # worst..best


def test_unsupported_failed_and_ok_languages_are_distinct_and_never_scored_zero(env):
    # zul ok, xyz unsupported (not in the benchmark), nso declared by SIB-200 but its file is missing
    code = run(env, ["base"], "--benchmarks", "sib200", "--languages", "zul", "xyz", "nso")
    m = read_json(mdir(env, "base") / "sib200" / "metrics.json")
    st = {k: v["status"] for k, v in m["per_language"].items()}
    assert st == {"zul": "ok", "xyz": "unsupported", "nso": "failed"}
    assert "primary" not in m["per_language"]["xyz"] and "primary" not in m["per_language"]["nso"]
    assert m["overall"]["n_languages"] == 1 and m["status"] == "partial"
    assert "could not" in m["per_language"]["nso"]["error"] or "not found" in m["per_language"]["nso"]["error"]
    assert code == 1                                              # a failed unit is a non-zero exit
    assert read_json(mdir(env, "base") / "run.json")["status"] == "partial"


def test_one_failed_unit_does_not_discard_the_rest_of_the_run(env, bench_cfg):
    env["models"]["base"] = ScriptedModel("base", fail_on="What is 2+2")
    run(env, ["base"], "--benchmarks", "afrimgsm", "afrimmlu", "--languages", "zul", "--shots", "0")
    d = mdir(env, "base")
    assert read_json(d / "afrimgsm" / "metrics.json")["per_language"]["zul"]["status"] == "failed"
    assert read_json(d / "afrimmlu" / "metrics.json")["status"] == "complete"
    assert "scripted failure" in read_json(d / "afrimgsm" / "metrics.json")["per_language"]["zul"]["error"]


def test_interrupted_run_is_marked_and_resumable(env):
    class Interrupt(ScriptedModel):
        def generate(self, *a, **k):
            raise KeyboardInterrupt
    env["models"]["base"] = Interrupt("base")
    code = run(env, ["base"], "--benchmarks", "afrimmlu", "afrimgsm", "--languages", "zul", "eng", "--shots", "0")
    assert code == 130
    assert read_json(mdir(env, "base") / "run.json")["status"] == "interrupted"
    # afrimmlu finished before the interrupt; afrimgsm has no finished language
    assert read_json(mdir(env, "base") / "afrimmlu" / "metrics.json")["status"] == "complete"
    env["models"]["base"] = ScriptedModel("base")
    before = (mdir(env, "base") / "afrimmlu" / "predictions" / "zul.jsonl").stat().st_mtime_ns
    assert run(env, ["base"], "--resume", "--benchmarks", "afrimmlu", "afrimgsm", "--languages", "zul", "eng",
               "--shots", "0") == 0
    assert read_json(mdir(env, "base") / "run.json")["status"] == "complete"
    assert read_json(mdir(env, "base") / "afrimgsm" / "metrics.json")["status"] == "complete"
    assert (mdir(env, "base") / "afrimmlu" / "predictions" / "zul.jsonl").stat().st_mtime_ns == before  # not redone


def test_rerunning_an_existing_run_id_is_refused_without_resume(env, capsys):
    run(env, ["base"], "--benchmarks", "afrimmlu", "--languages", "zul")
    assert run(env, ["base"], "--benchmarks", "afrimmlu", "--languages", "zul") == 2
    assert "--resume" in capsys.readouterr().err


def test_resume_with_different_settings_is_refused(env):
    run(env, ["base"], "--benchmarks", "afrimmlu", "--languages", "zul", "--shots", "0")
    assert run(env, ["base"], "--resume", "--benchmarks", "afrimmlu", "--languages", "zul", "--shots", "2") == 1
    m = read_json(mdir(env, "base") / "run.json")
    assert "different settings" in m["benchmarks"]["afrimmlu"]["error"]


def test_no_predictions_flag_keeps_scores_and_samples_only(env):
    run(env, ["base"], "--benchmarks", "afrimmlu", "--languages", "zul", "--no-predictions")
    d = mdir(env, "base") / "afrimmlu"
    assert (d / "metrics.json").exists() and not (d / "predictions").exists()


def test_model_load_failure_marks_the_run_failed(env, monkeypatch, capsys):
    def boom(name, spec):
        raise OSError("weights not found")
    monkeypatch.setattr(runner, "load_model", boom)
    assert run(env, ["base"], "--benchmarks", "afrimmlu") == 1
    r = read_json(mdir(env, "base") / "run.json")
    assert r["status"] == "failed" and "weights not found" in r["error"]


def test_compare_sign_convention_relative_change_and_protocol_flags(env, capsys):
    # base always picks choice 0, sft always choice 1 -> accuracies differ deterministically
    run(env, ["base", "sft"], "--benchmarks", "afrimmlu", "afrixnli", "--languages", "zul", "eng")
    assert compare.main(["--results-dir", str(env["results"]), "--baseline", "base", "--candidate", "sft",
                         "--by-language", "--benchmarks-config", str(env["bcfg"])]) == 0
    out = capsys.readouterr().out
    assert "Positive Δ = candidate better" in out and "`r1/sft` vs `r1/base`" in out
    mb = read_json(mdir(env, "base") / "afrimmlu" / "metrics.json")["overall"]["primary"]
    ms = read_json(mdir(env, "sft") / "afrimmlu" / "metrics.json")["overall"]["primary"]
    row = next(line for line in out.splitlines() if line.startswith("| afrimmlu |"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert float(cells[2]) == pytest.approx(mb, abs=0.05) and float(cells[3]) == pytest.approx(ms, abs=0.05)
    assert float(cells[4]) == pytest.approx(ms - mb, abs=0.1)                    # candidate - baseline
    assert cells[5].endswith("%") and "PROTOCOL DIFFERS" not in row
    assert "Holm" in out
    zrow = next(line for line in out.splitlines() if line.startswith("| zul |"))   # per-language row
    z = [c.strip() for c in zrow.strip("|").split("|")]
    zb = read_json(mdir(env, "base") / "afrimmlu" / "metrics.json")["per_language"]["zul"]["primary"]
    zs = read_json(mdir(env, "sft") / "afrimmlu" / "metrics.json")["per_language"]["zul"]["primary"]
    assert float(z[4]) == pytest.approx(zs - zb, abs=0.1) and float(z[2]) == pytest.approx(zb, abs=0.05)


def test_compare_flags_protocol_differences_and_refuses_synthetic(env, capsys):
    run(env, ["base"], "--benchmarks", "afrimmlu", "--languages", "zul", "--shots", "0")
    run(env, ["sft"], "--benchmarks", "afrimmlu", "--languages", "zul", "--shots", "2")
    compare.main(["--results-dir", str(env["results"]), "--baseline", "base", "--candidate", "sft"])
    assert "PROTOCOL DIFFERS: shots: 0 vs 2" in capsys.readouterr().out
    run(env, ["fake"], "--benchmarks", "afrimmlu", "--languages", "zul")
    assert compare.main(["--results-dir", str(env["results"]), "--baseline", "base", "--candidate", "fake"]) == 1
    assert "SYNTHETIC" in capsys.readouterr().err
    assert compare.main(["--results-dir", str(env["results"]), "--baseline", "base", "--candidate", "fake",
                         "--allow-synthetic"]) == 0


def test_compare_overall_uses_only_languages_ok_for_both_models(env, capsys):
    run(env, ["base"], "--benchmarks", "sib200", "--languages", "zul", "eng")
    run(env, ["sft"], "--benchmarks", "sib200", "--languages", "zul", "nso")        # nso fails for sft
    compare.main(["--results-dir", str(env["results"]), "--baseline", "base", "--candidate", "sft",
                  "--by-language"])
    out = capsys.readouterr().out
    assert "1 langs" in out                                       # only zul is shared
    assert "| nso |" in out and "failed" in out and "| eng |" in out and "missing" in out


def test_compare_confidence_interval_and_mcnemar_from_predictions(env, capsys):
    run(env, ["base", "sft"], "--benchmarks", "afrixnli", "--languages", "zul")
    compare.main(["--results-dir", str(env["results"]), "--baseline", "base", "--candidate", "sft",
                  "--by-language"])
    out = capsys.readouterr().out
    row = next(line for line in out.splitlines() if line.startswith("| zul |"))
    assert "[" in row and "(" in row                              # CI and Holm-adjusted p present


def test_inspect_cli_shows_samples_and_filters(env, capsys):
    run(env, ["base"], "--benchmarks", "afrimmlu", "--languages", "zul", "eng")
    base = ["--results-dir", str(env["results"]), "--benchmark", "afrimmlu", "--model", "base"]
    assert inspect_cli.main(base) == 0
    out = capsys.readouterr().out
    assert "benchmark afrimmlu" in out and "Rendered prompt" in out and "### 1." in out
    assert inspect_cli.main([*base, "--wrong", "--language", "eng", "--n", "2"]) == 0
    out = capsys.readouterr().out
    assert "showing 2 of" in out and out.count("INCORRECT") == 2 and "| zul |" not in out
    assert inspect_cli.main([*base, "--id", "zul-test-0003"]) == 0
    assert "zul-test-0003" in capsys.readouterr().out
    assert inspect_cli.main([*base, "--model", "nope"]) == 1


def test_inspect_flags_synthetic_runs_and_stale_runs(env, capsys):
    run(env, ["fake"], "--benchmarks", "afrimmlu", "--languages", "zul")
    inspect_cli.main(["--results-dir", str(env["results"]), "--benchmark", "afrimmlu", "--model", "fake"])
    assert "SYNTHETIC" in capsys.readouterr().out
    run(env, ["base"], "--benchmarks", "afrimmlu", "--languages", "zul")
    rj = mdir(env, "base") / "run.json"
    r = read_json(rj)
    r.update(status="running", heartbeat_utc="2020-01-01T00:00:00Z")
    rj.write_text(json.dumps(r))
    inspect_cli.main(["--results-dir", str(env["results"]), "--benchmark", "afrimmlu", "--model", "base"])
    assert "STALE" in capsys.readouterr().out


def test_coverage_distinguishes_zero_from_unsupported_failed_and_not_run(env, capsys):
    run(env, ["base"], "--benchmarks", "afrimmlu", "sib200", "--languages", "zul", "nso")
    compare.main(["--coverage", "--model", "base", "--results-dir", str(env["results"]),
                  "--benchmarks", "afrimmlu", "sib200", "--benchmarks-config", str(env["bcfg"])])
    out = capsys.readouterr().out
    rows = {ln.split("|")[1].strip(): [c.strip() for c in ln.split("|")[2:-1]] for ln in out.splitlines()
            if ln.startswith("| ") and not ln.startswith("| lang")}
    assert rows["nso"] == ["n/a", "FAIL"]       # AfriMMLU has no nso; SIB-200 declares it but the run failed
    assert rows["eng"] == ["--", "--"]          # in both datasets, simply not run
    assert float(rows["zul"][0]) >= 0           # a real number (possibly 0.0), never confused with n/a


def test_coverage_without_a_model_is_dataset_coverage_only(env, capsys):
    compare.main(["--coverage", "--results-dir", str(env["results"]), "--benchmarks-config",
                  str(REPO_ROOT / "configs" / "benchmarks.yaml")])
    out = capsys.readouterr().out
    assert "| zul |" in out and "n/a" in out and "**languages**" in out


def test_aggregate_excludes_non_ok_languages():
    per = {"a": {"status": "ok", "primary": 80.0, "n": 10, "metrics": {"accuracy": 80.0}, "groups": {}},
           "b": {"status": "ok", "primary": 40.0, "n": 1000, "metrics": {"accuracy": 40.0}, "groups": {}},
           "c": {"status": "failed", "error": "x"}, "d": {"status": "unsupported"}}
    agg = aggregate(per)
    assert agg["primary"] == 60.0 and agg["n_languages"] == 2 and agg["n_examples"] == 1010
    assert aggregate({"c": {"status": "failed"}})["primary"] is None


def test_adapter_notes_such_as_prompt_truncation_reach_the_example_warnings(env):
    env["models"]["base"] = ScriptedModel("base", notes=["prompt was 9000 tokens, cut to the last 8192"])
    run(env, ["base"], "--benchmarks", "afrimmlu", "afrimgsm", "--languages", "zul", "--shots", "0")
    for b in ("afrimmlu", "afrimgsm"):
        recs = read_jsonl(mdir(env, "base") / b / "predictions" / "zul.jsonl")
        assert all("cut to the last 8192" in " ".join(r["warnings"]) for r in recs)


def _sides(env):
    base, cand = (compare.Side(str(env["results"]), m, "r1") for m in ("base", "sft"))
    base.resolve(), cand.resolve()
    return base, cand


def test_compare_uses_mcnemar_only_for_right_or_wrong_scores(env):
    env["models"]["base"] = ScriptedModel("base", say="DATE: today $$ DATE: tomorrow")   # graded F1 (0.67)
    env["models"]["sft"] = ScriptedModel("sft", say="TIME: 6:30 $$ DATE: today")
    run(env, ["base", "sft"], "--benchmarks", "injongo_slots", "afrimmlu", "--languages", "zul", "--shots", "0")
    base, cand = _sides(env)
    assert compare.paired(base, cand, "afrimmlu", "zul")["test"] == "McNemar exact"
    slots = compare.paired(base, cand, "injongo_slots", "zul")      # graded per-example F1
    assert slots["test"] == "bootstrap" and slots["n_paired"] == 8


def test_compare_gives_no_statistics_when_example_ids_collide(env):
    """Collapsing duplicate ids into a dict once turned 640 examples into 16 and produced a
    nonsense confidence interval. Now: no statistics instead of wrong ones."""
    run(env, ["base", "sft"], "--benchmarks", "afrimmlu", "--languages", "zul")
    f = mdir(env, "sft") / "afrimmlu" / "predictions" / "zul.jsonl"
    recs = read_jsonl(f)
    recs[1]["id"] = recs[0]["id"]
    f.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    base, cand = _sides(env)
    assert compare.paired(base, cand, "afrimmlu", "zul") is None


def test_resume_keeps_the_summary_of_benchmarks_from_earlier_invocations(env):
    run(env, ["base"], "--benchmarks", "afrimmlu", "--languages", "zul")
    run(env, ["base"], "--resume", "--benchmarks", "sib200", "--languages", "zul")
    r = read_json(mdir(env, "base") / "run.json")
    assert set(r["benchmarks"]) == {"afrimmlu", "sib200"}
    assert set(r["settings"]["benchmarks"]) == {"afrimmlu", "sib200"}


@pytest.mark.parametrize("bench", ["afrimmlu", "injongo_slots", "flores200_en2x"])
def test_confidence_interval_is_for_the_same_number_as_the_reported_delta(env, bench):
    """The bootstrap statistic must be the headline metric (corpus chrF++, pooled slot F1), or a
    table can show a delta outside its own interval (seen once on a real run)."""
    env["models"]["base"] = ScriptedModel("base", pick=0, say="DATE: today $$ DATE: tomorrow")
    env["models"]["sft"] = ScriptedModel("sft", pick=1, say="TIME: 6:30 $$ DATE: today")
    run(env, ["base", "sft"], "--benchmarks", bench, "--languages", "zul", "--shots", "0")
    base, cand = _sides(env)
    pr = compare.paired(base, cand, bench, "zul")
    reported = (read_json(mdir(env, "sft") / bench / "metrics.json")["per_language"]["zul"]["primary"]
                - read_json(mdir(env, "base") / bench / "metrics.json")["per_language"]["zul"]["primary"])
    observed = pr["score"](pr["B"].sum(0)) - pr["score"](pr["A"].sum(0))
    assert observed == pytest.approx(reported, abs=1e-6)
