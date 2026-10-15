"""FLORES-200 machine translation (facebook/flores, original release; `devtest`, 1012 sentences).

Two benchmarks share this class: `flores200_en2x` (English -> African language) and
`flores200_x2en` (African language -> English). Method: instruction-style greedy generation,
scored with corpus chrF++ (primary), BLEU (sacrebleu 13a) and, when the tokeniser is available,
spBLEU (FLORES-200 SentencePiece). The FLORES-200 `test` split is hidden by its authors, so
`devtest` is the evaluation split and `dev` supplies few-shot examples.

Note: `facebook/flores` is no longer updated; FLORES+ (openlanguagedata/flores_plus) is a
different, revised release and is NOT substituted here.
"""

from __future__ import annotations

import re

from eval.benchmarks import Benchmark, Example, Request, pick_shots
from eval.data import fetch, read_parquet
from eval.metrics import bleu, chrf_pp, sentence_chrf_pp, spbleu
from eval.models import Generation


class Flores200(Benchmark):
    kind = "generate"
    primary = "chrf++"
    template_id = "flores200-v1"
    instruction = ("Translate the following text from {src} to {tgt}. "
                   "Output only the translation.")
    scoring = ("corpus chrF++ (primary), BLEU and spBLEU per language; per-example value is "
               "sentence-level chrF++ (the corpus score is not a mean of these)")
    max_shots = 10

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        from eval.languages import NAMES

        self.names = NAMES
        self.direction = self.cfg["direction"]  # "en2x" | "x2en"

    def _split(self, code: str, split: str) -> dict[int, str]:
        path = fetch(self.cfg["dataset"], f"data/language/{code}/{split}-00000-of-00001.parquet",
                     self.cfg.get("revision"), self.data_root)
        return {int(r["id"]): r["sentence"] for r in read_parquet(path)}

    def _pairs(self, language: str, split: str) -> list[Example]:
        code = self.dataset_code(language)
        other, eng = self._split(code, split), self._split(self.cfg["english_code"], split)
        if set(other) != set(eng):
            raise ValueError(f"flores {code}/{split}: sentence ids do not align with English")
        out = []
        for i in sorted(eng):
            src, tgt = (eng[i], other[i]) if self.direction == "en2x" else (other[i], eng[i])
            out.append(Example(id=f"{language}-{self.direction}-{i:04d}", language=language,
                               inputs={"source": src}, reference=tgt))
        return out

    def _load(self, language):
        return self._pairs(language, self.cfg.get("eval_split", "devtest"))

    def _names(self, language: str) -> tuple[str, str]:
        lang = self.names.get(language, language)
        return ("English", lang) if self.direction == "en2x" else (lang, "English")

    def request(self, ex):
        src, tgt = self._names(ex.language)
        parts = [self.instruction.format(src=src, tgt=tgt)]
        if self.shots:
            pool = self._pairs(ex.language, self.cfg.get("fewshot_split", "dev"))
            parts += [f"{src}: {s.inputs['source']}\n{tgt}: {s.reference}"
                      for s in pick_shots(pool, self.shots, self.seed)]
        parts.append(f"{src}: {ex.inputs['source']}\n{tgt}:")
        return Request("\n\n".join(parts), max_new_tokens=int(self.cfg.get("max_new_tokens", 400)),
                       stop=(f"\n{src}:",))

    def score(self, ex, req, resp: Generation):
        _, tgt = self._names(ex.language)
        raw, warnings = resp.text, []
        pred = raw.strip()
        pred = re.sub(rf"^{re.escape(tgt)}\s*:\s*", "", pred)  # drop an echoed target-language label
        label = pred.split(":", 1)[0]
        if ":" in pred and label in set(self.names.values()):
            warnings.append(f"output starts with a language label {label + ':'!r} that was kept in the "
                            "scored text (only the expected target label is removed)")
        if "\n" in pred:
            warnings.append("multi-line output kept whole (possible preamble); see raw_output")
        if not pred:
            warnings.append("empty output")
        if resp.truncated:
            warnings.append("generation hit max_new_tokens")
        value = sentence_chrf_pp(pred, ex.reference) if pred else 0.0
        return {
            "prediction": pred, "correct": None, "value": value, "raw_output": raw,
            "note": (f"sentence chrF++ = {value:.1f} vs the reference. Reported scores are "
                     "corpus-level over all sentences of the language; this is only this "
                     "sentence's own chrF++."),
            "warnings": warnings, "detail": {"n_new_tokens": resp.n_new_tokens},
        }

    def summarize(self, records):
        hyps = [r["prediction"] for r in records]
        refs = [r["reference"] for r in records]
        metrics = {"chrf++": chrf_pp(hyps, refs), "bleu": bleu(hyps, refs)}
        sp = spbleu(hyps, refs)
        if sp is not None:
            metrics["spbleu"] = sp
        return {"n": len(records), "primary": metrics["chrf++"], "metrics": metrics, "groups": {},
                "extras": {"n_empty": sum(not h for h in hyps),
                           "spbleu_available": sp is not None}}
