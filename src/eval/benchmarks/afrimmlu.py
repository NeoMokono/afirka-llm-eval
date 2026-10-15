"""AfriMMLU (IrokoBench): 5-subject MMLU subset translated into African languages.

Method: zero-shot by default (as in the IrokoBench main results), multiple choice scored by the
log-likelihood of the answer letter A-D, not by free generation. Few-shot examples, when asked
for, are the first k dev questions of the same subject (the MMLU convention).
"""

from __future__ import annotations

import ast

from eval.benchmarks import ChoiceBenchmark, Example, Request
from eval.data import fetch, read_tsv

LETTERS = ["A", "B", "C", "D"]


class Afrimmlu(ChoiceBenchmark):
    template_id = "afrimmlu-v1"
    instruction = (
        "The following are multiple choice questions (with answers) about {subject}. "
        "Respond with only the letter (A, B, C or D) of the correct option."
    )
    scoring = "argmax of log P(letter | prompt) over A-D; accuracy on 500 test questions per language"
    class_labels = tuple(LETTERS)
    max_shots = 5

    def _rows(self, language: str, split_file: str) -> list[Example]:
        code = self.dataset_code(language)
        path = fetch(self.cfg["dataset"], f"data/{code}/{split_file}.tsv",
                     self.cfg.get("revision"), self.data_root)
        out = []
        for i, row in enumerate(read_tsv(path)):
            choices = ast.literal_eval(row["choices"])
            if len(choices) != 4 or row["answer"] not in LETTERS:
                raise ValueError(f"afrimmlu {code}/{split_file} row {i}: malformed choices/answer")
            out.append(Example(
                id=f"{language}-{split_file}-{i:04d}", language=language,
                inputs={"subject": row["subject"], "question": row["question"], "choices": choices},
                reference=row["answer"], group=row["subject"]))
        return out

    def _load(self, language):
        return self._rows(language, self.cfg.get("eval_split", "test"))

    def _block(self, ex: Example, answer: str | None) -> str:
        opts = "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, ex.inputs["choices"], strict=True))
        return f"{ex.inputs['question']}\n{opts}\nAnswer:" + (f" {answer}" if answer else "")

    def request(self, ex):
        subject = ex.inputs["subject"].replace("_", " ")
        parts = [self.instruction.format(subject=subject)]
        if self.shots:
            key = f"dev|{ex.language}"
            if key not in self._cache:
                self._cache[key] = self._rows(ex.language, self.cfg.get("fewshot_split", "dev"))
            pool = [e for e in self._cache[key] if e.group == ex.group]
            parts += [self._block(s, s.reference) for s in pool[: self.shots]]
        parts.append(self._block(ex, None))
        return Request("\n\n".join(parts), choices=list(LETTERS))
