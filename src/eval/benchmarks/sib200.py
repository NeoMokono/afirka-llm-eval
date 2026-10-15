"""SIB-200: 7-way topic classification of FLORES-200 sentences, 205 languages.

Method: zero-shot by default; the category name is scored by log-likelihood (so multi-token
labels such as "science/technology" are compared by summed token log-probs). Reports accuracy
and macro-F1. Test split: 204 sentences per language, label-imbalanced (51 vs 17), so macro-F1
and the majority-class rate matter.
"""

from __future__ import annotations

from eval.benchmarks import ChoiceBenchmark, Example, Request, pick_shots
from eval.data import fetch, read_tsv


class Sib200(ChoiceBenchmark):
    template_id = "sib200-v1"
    scoring = "argmax of log P(category name | prompt) over the 7 categories"
    report_macro_f1 = True
    max_shots = 14

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.class_labels = tuple(self.cfg["labels"])
        self.instruction = ("Classify the topic of the sentence into exactly one of these "
                            f"categories: {', '.join(self.class_labels)}. Answer with the category only.")

    def _rows(self, language: str, split_file: str) -> list[Example]:
        code = self.dataset_code(language)
        path = fetch(self.cfg["dataset"], f"data/{code}/{split_file}.tsv",
                     self.cfg.get("revision"), self.data_root)
        out = []
        for row in read_tsv(path):
            if row["category"] not in self.class_labels:
                raise ValueError(f"sib200 {code}/{split_file}: unknown category {row['category']!r}")
            out.append(Example(id=f"{language}-{row['index_id']}", language=language,
                               inputs={"text": row["text"]}, reference=row["category"]))
        return out

    def _load(self, language):
        return self._rows(language, self.cfg.get("eval_split", "test"))

    @staticmethod
    def _block(ex: Example, answer: str | None) -> str:
        return f"Sentence: {ex.inputs['text']}\nCategory:" + (f" {answer}" if answer else "")

    def request(self, ex):
        parts = [self.instruction]
        if self.shots:
            pool = self._rows(ex.language, self.cfg.get("fewshot_split", "train"))
            parts += [self._block(s, s.reference)
                      for s in pick_shots(pool, self.shots, self.seed, distinct="reference")]
        parts.append(self._block(ex, None))
        return Request("\n\n".join(parts), choices=list(self.class_labels))
