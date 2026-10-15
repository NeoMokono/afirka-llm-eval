"""Synthetic fixtures: tiny datasets in the exact Hugging Face file layouts the adapters read,
and a scripted model. No network, no downloads, no real data. The text is invented."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from eval.models import Generation, Scored

REPO_ROOT = Path(__file__).resolve().parent.parent


def _tsv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(header)
        w.writerows(rows)


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def build_data_root(root: Path) -> None:
    letters = "ABCD"
    # --- AfriMMLU: 2 subjects, quotes and an embedded newline in a field (csv must cope)
    for lang in ("zul", "eng"):
        d = root / "masakhane__afrimmlu" / "data" / lang
        rows = []
        for i in range(8):
            q = f'Question {i} "quoted"\nsecond line' if i == 0 else f"Question {i} about {lang}"
            # skewed answers (A x4, B x2, C, D): "always A" and "always B" must score differently,
            # otherwise a sign error in a comparison would be invisible (delta == 0)
            rows.append([q, str([f"c{i}a", f"c{i}b", f"c{i}c", f"c{i}d"]), "AAABBCDA"[i],
                         "global_facts" if i % 2 else "international_law"])
        _tsv(d / "test.tsv", ["question", "choices", "answer", "subject"], rows)
        dev = [[("global_facts", "international_law")[i % 2], f"Dev question {i}",
                str(["w", "x", "y", "z"]), letters[i % 4]] for i in range(6)]
        _tsv(d / "dev.tsv", ["subject", "question", "choices", "answer"], dev)
    # --- AfriXNLI: balanced labels 0,1,2
    for lang in ("zul", "eng"):
        d = root / "masakhane__afrixnli" / "data" / lang
        _tsv(d / "test.tsv", ["premise", "hypothesis", "label"],
             [[f"Premise {i}", f"Hypothesis {i}", str(i % 3)] for i in range(9)])
        _tsv(d / "dev.tsv", ["premise", "hypothesis", "label"],
             [[f"Dev premise {i}", f"Dev hypothesis {i}", str(i % 3)] for i in range(6)])
    # --- AfriMGSM: numeric answers, worked solutions only in dev
    for lang in ("zul", "eng"):
        d = root / "masakhane__afrimgsm" / "data" / lang
        _tsv(d / "test.tsv", ["question", "answer", "answer_number", "equation_solution"],
             [[f"What is {i}+{i}?", "", str(2 * i), ""] for i in range(1, 7)])
        _tsv(d / "dev.tsv", ["question", "answer", "answer_number", "equation_solution"],
             [[f"Dev {i}+1?", f"Add one: {i}+1 = {i + 1}. The answer is {i + 1}.", str(i + 1), ""]
              for i in range(1, 9)])
    # --- Belebele
    for code in ("zul_Latn", "eng_Latn"):
        _jsonl(root / "facebook__belebele" / "data" / f"{code}.jsonl", [
            {"link": f"https://example.org/{i // 2}", "question_number": i % 2 + 1,
             "flores_passage": f"Passage {i // 2}.", "question": f"Query {i}?",
             "mc_answer1": "one", "mc_answer2": "two", "mc_answer3": "three", "mc_answer4": "four",
             "correct_answer_num": str(i % 4 + 1), "dialect": code, "ds": "2023-07-21"}
            for i in range(8)])
    # --- SIB-200
    cats = ["science/technology", "travel", "politics", "sports", "health", "entertainment", "geography"]
    for code in ("zul_Latn", "eng_Latn"):
        for split, n in (("test", 14), ("dev", 7), ("train", 14)):
            _tsv(root / "Davlan__sib200" / "data" / code / f"{split}.tsv", ["index_id", "category", "text"],
                 [[str(100 + i), cats[i % 7], f"{split} sentence {i}"] for i in range(n)])
    # --- FLORES-200 parquet, aligned on id
    for code, tag in (("zul_Latn", "tgt"), ("eng_Latn", "eng")):
        for split, n in (("devtest", 6), ("dev", 4)):
            table = pa.table({"id": list(range(1, n + 1)), "URL": ["u"] * n, "domain": ["d"] * n,
                              "topic": ["t"] * n, "has_image": [0] * n, "has_hyperlink": [0] * n,
                              "sentence": [f"{tag} {split} sentence {i}" for i in range(1, n + 1)]})
            p = root / "facebook__flores" / "data" / "language" / code / f"{split}-00000-of-00001.parquet"
            p.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, p)
    # --- INJONGO: zul normal; eng train CONTAINS every eng test text (the real dataset's quirk)
    def inj_rows(prefix: str, n: int, tag: str, unique_ids: bool = False) -> list[dict]:
        # Like the real dataset outside `eng`: example_id repeats (here 4 values over 8 rows)
        out = []
        for i in range(n):
            intent = ["alarm", "weather", "recipe", "balance"][i % 4]
            has = i % 3 != 0
            out.append({"intent": intent, "text": f"{tag} utterance {i} at 6:30",
                        "spans": [{"start_byte": 0, "limit_byte": 3, "label": "TIME"}] if has else [],
                        "target": "TIME: 6:30 $$ DATE: today" if has else "",
                        "example_id": f"{prefix}-{(i if unique_ids else i % 4):08d}"})
        return out
    d = root / "masakhane__InjongoIntent"
    _jsonl(d / "zul" / "test.jsonl", inj_rows("test", 8, "zul"))
    _jsonl(d / "zul" / "train.jsonl", inj_rows("train", 12, "zul-train"))
    eng_test = [dict(r, raw="raw " + r["text"]) for r in inj_rows("test", 8, "eng", unique_ids=True)]
    _jsonl(d / "eng" / "test.jsonl", eng_test)
    _jsonl(d / "eng" / "train.jsonl", eng_test + [dict(r, raw="r") for r in inj_rows("train", 6, "eng-extra", True)])


@pytest.fixture(scope="session")
def data_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("data")
    build_data_root(root)
    return root


@pytest.fixture(scope="session")
def bench_cfg() -> dict:
    """The real benchmarks.yaml (labels, intents, templates' config) with each language map cut
    down to the fixture languages. `nso` is declared but has no fixture file: it exercises the
    'failed' path, while a language missing from the map exercises 'unsupported'."""
    cfg = yaml.safe_load(open(REPO_ROOT / "configs" / "benchmarks.yaml", encoding="utf-8"))["benchmarks"]
    for c in cfg.values():
        full = c["languages"]
        keep = {k: full[k] for k in ("zul", "eng", "nso") if k in full}
        c["languages"] = keep
    cfg["flores200_en2x"]["languages"].pop("eng", None)
    cfg["flores200_x2en"]["languages"].pop("eng", None)
    return cfg


class ScriptedModel:
    """Deterministic stand-in: always picks choice `pick` and always generates `say`."""

    def __init__(self, name: str, pick: int = 0, say: str = "The answer is 4", synthetic: bool = False,
                 fail_on: str | None = None, notes: list[str] | None = None):
        self.id, self.pick, self.say, self.synthetic, self.fail_on = name, pick, say, synthetic, fail_on
        self.notes = notes or []

    def score_choices(self, prompts, choices):
        out = []
        for p, cs in zip(prompts, choices, strict=True):
            lps = [-5.0] * len(cs)
            lps[min(self.pick, len(cs) - 1)] = -0.1
            out.append(Scored(lps, f"<chat>{p}", list(self.notes)))
        return out

    def generate(self, prompts, max_new_tokens, stop=()):
        if self.fail_on and any(self.fail_on in p for p in prompts):
            raise RuntimeError("scripted failure")
        return [Generation(self.say, f"<chat>{p}", 3, notes=list(self.notes)) for p in prompts]

    def metadata(self):
        return {"id": self.id, "type": "scripted", "prompt_mode": "raw_completion", "libraries": {}}


@pytest.fixture
def scripted():
    return ScriptedModel
