"""The per-item table: flattening, identity columns, and that every score re-derives from it."""

import json

import pytest
import yaml

from eval import runner, table
from eval.results import atomic_write_json, read_json
from tests.conftest import ScriptedModel

ALL_TASKS = ["afrimmlu", "afrixnli", "belebele", "sib200", "injongo_intent", "injongo_slots",
             "afrimgsm", "flores200_en2x", "flores200_x2en"]


@pytest.fixture
def env(tmp_path, data_root, bench_cfg, monkeypatch):
    models = {"base": ScriptedModel("base", pick=0), "sft": ScriptedModel("sft", pick=1),
              "fake": ScriptedModel("fake", synthetic=True)}
    monkeypatch.setattr(runner, "load_model", lambda name, spec: models[name])
    mcfg = tmp_path / "models.yaml"
    mcfg.write_text(yaml.safe_dump({"models": {k: {"type": "mock"} for k in models}}))
    bcfg = tmp_path / "benchmarks.yaml"
    bcfg.write_text(yaml.safe_dump({"benchmarks": bench_cfg}))
    return {"results": tmp_path / "results", "mcfg": mcfg, "bcfg": bcfg, "data": data_root}


def run(env, models, *extra, run_id="r1"):
    return runner.main(["--model", *models, "--results-dir", str(env["results"]),
                        "--models-config", str(env["mcfg"]), "--benchmarks-config", str(env["bcfg"]),
                        "--data-root", str(env["data"]), "--run-id", run_id, *extra])


@pytest.fixture
def built(env):
    assert run(env, ["base", "sft"], "--languages", "zul", "eng") == 0
    rows = table.build_rows(env["results"])
    path = env["results"] / "items.parquet"
    table.write_table(rows, path)
    return env, rows, table.read_table(path)


def test_core_columns_come_first_in_the_specified_order(built):
    _, _, t = built
    assert t.column_names[:10] == ["model", "checkpoint", "seed", "task", "language", "item_id",
                                   "prompt_hash", "prediction", "gold", "logprob"]
    assert t.column_names == table.COLUMNS


def test_one_row_per_saved_prediction_for_every_task(built):
    env, rows, _ = built
    assert {r["task"] for r in rows} == set(ALL_TASKS)
    saved = sum(len(list((p).read_text().splitlines())) for p in env["results"].glob("*/*/*/predictions/*.jsonl"))
    assert len(rows) == saved > 0


def test_keys_are_unique(built):
    _, rows, _ = built
    keys = [tuple(r[c] for c in table.KEY) for r in rows]
    assert len(keys) == len(set(keys))


def test_logprob_is_that_of_the_prediction_and_only_exists_for_choice_tasks(built):
    _, rows, _ = built
    choice = [r for r in rows if r["task"] == "afrimmlu"]
    assert choice
    for r in choice:
        lps = json.loads(r["logprobs"])
        assert r["logprob"] == pytest.approx(lps[r["prediction"]])
        assert r["logprob"] == max(lps.values())          # prediction is the argmax
        assert r["option_mass"] == pytest.approx(sum(2.718281828459045 ** v for v in lps.values()), abs=1e-3)
    assert all(r["logprob"] is None and r["logprobs"] is None
               for r in rows if r["task"].startswith("flores") or r["task"] == "afrimgsm")


def test_prompt_hash_is_stable_across_models_for_the_same_item(built):
    _, rows, _ = built
    by_item: dict[tuple, set] = {}
    for r in rows:
        by_item.setdefault((r["task"], r["language"], r["item_id"]), set()).add(r["prompt_hash"])
    assert by_item and all(len(h) == 1 for h in by_item.values())
    assert all(len(r["prompt_hash"]) == 16 for r in rows)


def test_prediction_and_gold_are_strings_whatever_the_task_type(built):
    _, rows, t = built
    assert all(isinstance(r["prediction"], str) or r["prediction"] is None for r in rows)
    assert all(isinstance(r["gold"], str) for r in rows)
    mgsm = [r for r in rows if r["task"] == "afrimgsm"]
    assert mgsm and all(json.loads(r["gold"]) is not None for r in mgsm)    # numbers kept as JSON text
    assert str(t.schema.field("prediction").type) == "string"


def test_seed_checkpoint_and_synthetic_flag_come_from_the_run(built):
    _, rows, _ = built
    assert {r["seed"] for r in rows} == {0}
    assert {r["checkpoint"] for r in rows} == {"unversioned"}      # scripted models record no revision
    assert not any(r["synthetic"] for r in rows)


def test_every_stored_score_re_derives_from_the_table(built):
    env, _, t = built
    assert table.check(env["results"], t) == []


def test_check_notices_a_tampered_row(built):
    env, rows, _ = built
    rows = [dict(r) for r in rows]
    victim = next(r for r in rows if r["task"] == "afrimmlu" and r["score"] == 100.0)
    victim["score"] = 0.0
    path = env["results"] / "tampered.parquet"
    table.write_table(rows, path)
    problems = table.check(env["results"], table.read_table(path))
    assert len(problems) == 1 and "afrimmlu" in problems[0]


def test_synthetic_rows_are_left_out_unless_asked(env, capsys):
    assert run(env, ["fake"], "--benchmarks", "afrimmlu", "--languages", "zul") == 0
    assert table.main(["build", "--results-dir", str(env["results"])]) == 1       # nothing left
    assert table.main(["build", "--results-dir", str(env["results"]), "--allow-synthetic"]) == 0
    t = table.read_table(env["results"] / "items.parquet")
    assert set(t["synthetic"].to_pylist()) == {True}


def test_duplicate_item_ids_are_rejected(built):
    env, _, _ = built
    f = next(env["results"].glob("r1/base/afrimmlu/predictions/zul.jsonl"))
    lines = f.read_text().splitlines()
    f.write_text("\n".join([*lines, lines[0]]) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        table.build_rows(env["results"])


def test_run_filter_and_row_filter(built):
    env, _, t = built
    assert table.build_rows(env["results"], ["nope"]) == []
    sub = table.table_rows(t, task="afrimmlu", language="zul", model="sft")
    assert sub and {r["model"] for r in sub} == {"sft"}
    with pytest.raises(KeyError):
        table.table_rows(t, bogus=1)


@pytest.mark.parametrize("meta,expected", [
    (None, "unversioned"),
    ({"revision_resolved": "3e22461f65e8" + "0" * 28}, "3e22461f65e8"),
    ({"revision_resolved": "3e22461f65e8" + "0" * 28, "adapter": {"sha256": "ab" * 32}},
     "3e22461f65e8+adapter:abababababab"),
    ({"adapter": {"sha256": "cd" * 32}}, "unversioned+adapter:cdcdcdcdcdcd"),
])
def test_checkpoint_id(meta, expected):
    assert table.checkpoint_id(meta) == expected


def test_local_path_revision_is_hashed_to_a_short_stable_id():
    a = table.checkpoint_id({"revision_resolved": "local:/x/y config_sha256=abc"})
    assert a == table.checkpoint_id({"revision_resolved": "local:/x/y config_sha256=abc"})
    assert len(a) == 12 and a != table.checkpoint_id({"revision_resolved": "local:/x/z"})


def test_checkpoint_and_train_seed_use_the_recorded_run_metadata(env):
    assert run(env, ["sft"], "--benchmarks", "afrimmlu", "--languages", "zul") == 0
    rj = env["results"] / "r1" / "sft" / "run.json"
    meta = read_json(rj)
    meta["model"] = {"revision_resolved": "f" * 40, "adapter": {"sha256": "12" * 32},
                     "training": {"seed": 7}}
    atomic_write_json(rj, meta)
    rows = table.build_rows(env["results"])
    assert {r["checkpoint"] for r in rows} == {"ffffffffffff+adapter:121212121212"}
    assert {r["train_seed"] for r in rows} == {7}
