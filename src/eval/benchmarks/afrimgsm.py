"""AfriMGSM (IrokoBench): 250 GSM8K problems translated into African languages.

Method: instruction-style chain-of-thought generation (greedy), exact match on the final number.
Default is 8-shot with the dataset's 8 native-language worked solutions (the MGSM convention);
`--shots 0` gives a zero-shot instruction-only variant. The final answer is the number after the
last 'answer is'/'Answer:' cue, else the last number in the output (so native-language cues such
as 'Impendulo ithi 11' still parse); the fallback is flagged as a warning on the example.
"""

from __future__ import annotations

from eval.benchmarks import Benchmark, Example, Request, pick_shots
from eval.data import fetch, read_tsv
from eval.metrics import extract_final_number, numbers_match
from eval.models import Generation


class Afrimgsm(Benchmark):
    kind = "generate"
    primary = "exact_match"
    template_id = "afrimgsm-v1"
    instruction = ("Solve the following grade-school math problem. Reason step by step, then end "
                   'with the final numeric answer in the form "The answer is <number>".')
    scoring = "exact match of the extracted final number against answer_number (tolerance 1e-6)"
    max_shots = 8

    def _rows(self, language: str, split_file: str) -> list[Example]:
        code = self.dataset_code(language)
        path = fetch(self.cfg["dataset"], f"data/{code}/{split_file}.tsv",
                     self.cfg.get("revision"), self.data_root)
        out = []
        for i, row in enumerate(read_tsv(path)):
            out.append(Example(
                id=f"{language}-{split_file}-{i:04d}", language=language,
                inputs={"question": row["question"], "worked_solution": row.get("answer", "")},
                reference=float(row["answer_number"])))
        return out

    def _load(self, language):
        return self._rows(language, self.cfg.get("eval_split", "test"))

    @staticmethod
    def _num(x: float) -> str:
        return str(int(x)) if float(x).is_integer() else str(x)

    def request(self, ex):
        parts = [self.instruction]
        if self.shots:
            pool = self._rows(ex.language, self.cfg.get("fewshot_split", "dev"))
            for s in pick_shots(pool, self.shots, self.seed):
                solution = s.inputs["worked_solution"].strip() or f"The answer is {self._num(s.reference)}"
                parts.append(f"Question: {s.inputs['question']}\nAnswer: {solution}")
        parts.append(f"Question: {ex.inputs['question']}\nAnswer:")
        return Request("\n\n".join(parts), max_new_tokens=int(self.cfg.get("max_new_tokens", 512)),
                       stop=("\nQuestion:",))

    def score(self, ex, req, resp: Generation):
        value, how = extract_final_number(resp.text)
        warnings = []
        if how == "last_number":
            warnings.append("no 'answer is' cue found; used the last number in the output")
        if how == "none":
            warnings.append("parse failure: no number in the output")
        if resp.truncated:
            warnings.append("generation hit max_new_tokens before finishing")
        correct = numbers_match(value, ex.reference)
        return {
            "prediction": value, "correct": correct, "value": 100.0 if correct else 0.0,
            "raw_output": resp.text,
            "note": (f"extracted {value if value is not None else 'nothing'} ({how}); reference "
                     f"{self._num(ex.reference)}; {'match' if correct else 'no match'}"),
            "warnings": warnings, "detail": {"extraction": how, "n_new_tokens": resp.n_new_tokens},
        }

    def summarize(self, records):
        em = 100.0 * sum(r["correct"] for r in records) / len(records)
        return {"n": len(records), "primary": em, "metrics": {"exact_match": em}, "groups": {},
                "extras": {"n_parse_failures": sum(r["detail"]["extraction"] == "none" for r in records),
                           "n_fallback_last_number": sum(r["detail"]["extraction"] == "last_number"
                                                         for r in records),
                           "n_truncated": sum(any("max_new_tokens" in w for w in r["warnings"])
                                              for r in records)}}
