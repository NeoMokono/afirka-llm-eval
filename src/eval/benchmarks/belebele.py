"""Belebele: parallel multiple-choice reading comprehension over FLORES-200 passages.

Method: zero-shot, answer letter scored by log-likelihood. Only the test split exists (900
questions per language); the official few-shot settings draw examples from other datasets, so
few-shot is deliberately not implemented here rather than approximated.
"""

from __future__ import annotations

from eval.benchmarks import ChoiceBenchmark, Example, Request
from eval.data import fetch, read_jsonl

LETTERS = ["A", "B", "C", "D"]


class Belebele(ChoiceBenchmark):
    template_id = "belebele-v1"
    instruction = ("Given the following passage, query, and answer choices, output only the letter "
                   "(A, B, C, or D) corresponding to the correct answer.")
    scoring = "argmax of log P(letter | prompt) over A-D; accuracy on 900 test questions per language"
    class_labels = tuple(LETTERS)
    max_shots = 0

    def _load(self, language):
        code = self.dataset_code(language)
        path = fetch(self.cfg["dataset"], f"data/{code}.jsonl", self.cfg.get("revision"), self.data_root)
        out = []
        for i, row in enumerate(read_jsonl(path)):
            choices = [row[f"mc_answer{k}"] for k in range(1, 5)]
            if str(row["correct_answer_num"]) not in {"1", "2", "3", "4"}:
                raise ValueError(f"belebele {code} row {i}: bad correct_answer_num")
            out.append(Example(
                id=f"{language}-{i:04d}", language=language,
                inputs={"passage": row["flores_passage"], "question": row["question"],
                        "choices": choices, "link": row["link"]},
                reference=LETTERS[int(row["correct_answer_num"]) - 1]))
        return out

    def request(self, ex):
        opts = "\n".join(f"({L}) {c}" for L, c in zip(LETTERS, ex.inputs["choices"], strict=True))
        prompt = (f"{self.instruction}\n\n###\nPassage:\n{ex.inputs['passage']}\n###\n"
                  f"Query:\n{ex.inputs['question']}\n###\nChoices:\n{opts}\n###\nAnswer:")
        return Request(prompt, choices=list(LETTERS))
