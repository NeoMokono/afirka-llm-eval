"""Named language sets: the config stays true to the benchmark registry, and the runner resolves them."""

import yaml

from eval.benchmarks import BENCHMARK_NAMES, load_benchmarks_config
from eval.results import read_json
from eval.runner import load_language_sets
from tests.conftest import REPO_ROOT
from tests.test_pipeline import env, mdir, run  # noqa: F401  (env is a fixture)


def test_full_coverage_14_is_exactly_the_languages_every_benchmark_ships():
    cfg = load_benchmarks_config(REPO_ROOT / "configs" / "benchmarks.yaml")
    everywhere = set.intersection(*(set(cfg[b]["languages"]) for b in BENCHMARK_NAMES))
    sets = load_language_sets(REPO_ROOT / "configs" / "language_sets.yaml")
    assert set(sets["full-coverage-14"]) == everywhere
    assert len(sets["full-coverage-14"]) == 14


def _sets(tmp_path):
    p = tmp_path / "language_sets.yaml"
    p.write_text(yaml.safe_dump({"language_sets": {"pilot": ["zul"]}}))
    return ["--language-sets-config", str(p)]


def test_runner_resolves_a_language_set_and_records_it(env, tmp_path):  # noqa: F811
    assert run(env, ["base"], "--benchmarks", "afrimmlu", "--language-set", "pilot", *_sets(tmp_path)) == 0
    d = mdir(env, "base")
    settings = read_json(d / "run.json")["settings"]
    assert settings["language_set"] == "pilot" and settings["languages"] == ["zul"]
    assert set(read_json(d / "afrimmlu" / "metrics.json")["per_language"]) == {"zul"}


def test_runner_rejects_unknown_set_and_both_flags(env, tmp_path):  # noqa: F811
    extra = _sets(tmp_path)
    assert run(env, ["base"], "--language-set", "nope", *extra) == 2
    assert run(env, ["base"], "--language-set", "pilot", "--languages", "zul", *extra) == 2
