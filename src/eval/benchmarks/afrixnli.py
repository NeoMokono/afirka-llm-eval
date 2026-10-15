"""AfriXNLI (IrokoBench): XNLI subset translated into African languages.

Method: zero-shot by default; the three label words are scored by log-likelihood (the
IrokoBench/lm-eval approach for open models), so there is no parsing step. Scores are summed token
log-probs, so labels with more tokens are slightly disadvantaged for raw (non-chat) models.
Classes are balanced (200/200/200 per language), so accuracy and macro-F1 are close but not equal.
"""

from __future__ import annotations

from eval.benchmarks import ChoiceBenchmark, Example, Request, pick_shots
from eval.data import fetch, read_tsv

LABELS = ["entailment", "neutral", "contradiction"]  # dataset ints 0, 1, 2 (per dataset card)


class Afrixnli(ChoiceBenchmark):
    template_id = "afrixnli-v1"
    instruction = (
        "Decide the relationship between a premise and a hypothesis. Answer with exactly one word: "
        '"entailment" if the premise implies the hypothesis, "contradiction" if it contradicts '
        'the hypothesis, or "neutral" if neither.'
    )
    scoring = "argmax of log P(label word | prompt) over entailment/neutral/contradiction"
    class_labels = tuple(LABELS)
    report_macro_f1 = True
    max_shots = 12

    def _rows(self, language: str, split_file: str) -> list[Example]:
        code = self.dataset_code(language)
        path = fetch(self.cfg["dataset"], f"data/{code}/{split_file}.tsv",
                     self.cfg.get("revision"), self.data_root)
        out = []
        for i, row in enumerate(read_tsv(path)):
            if row["label"] not in {"0", "1", "2"}:
                raise ValueError(f"afrixnli {code}/{split_file} row {i}: bad label {row['label']!r}")
            out.append(Example(
                id=f"{language}-{split_file}-{i:04d}", language=language,
                inputs={"premise": row["premise"], "hypothesis": row["hypothesis"]},
                reference=LABELS[int(row["label"])]))
        return out

    def _load(self, language):
        return self._rows(language, self.cfg.get("eval_split", "test"))

    @staticmethod
    def _block(ex: Example, answer: str | None) -> str:
        return (f"Premise: {ex.inputs['premise']}\nHypothesis: {ex.inputs['hypothesis']}\nAnswer:"
                + (f" {answer}" if answer else ""))

    def request(self, ex):
        parts = [self.instruction]
        if self.shots:
            pool = self._rows(ex.language, self.cfg.get("fewshot_split", "dev"))
            parts += [self._block(s, s.reference)
                      for s in pick_shots(pool, self.shots, self.seed, distinct="reference")]
        parts.append(self._block(ex, None))
        return Request("\n\n".join(parts), choices=list(LABELS))
