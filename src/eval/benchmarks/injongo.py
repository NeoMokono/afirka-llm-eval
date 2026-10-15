"""INJONGO (masakhane/InjongoIntent): intent detection and slot filling for 16 African
languages + English, over banking, home, travel, utility and kitchen/dining utterances.

Two tasks on one dataset, registered as two benchmarks:
  injongo_intent  40-way intent classification, metric = accuracy.
  injongo_slots   slot filling, metric = micro span-F1 on (slot label, value) pairs.

Method: greedy instruction-style generation (the official LLM protocol also generates; it uses
five paraphrased prompts at temperature 0.5 and averages, whereas we use one fixed prompt and
greedy decoding). Slot F1 reuses the official `span_f1` parsing, reported as `slot_f1`; because
that parser drops any value containing ':' (e.g. 'TIME: 6:30 a.m.'), `slot_f1_colon_safe` is
reported next to it.

Dataset caveats (checked against the pinned revision, see docs/benchmarks.md): the `eng` subset
is English translations of utterances collected in the 16 languages, and all of `eng/test`
also appears in `eng/train`, so English few-shot examples exclude any test text.
"""

from __future__ import annotations

import re
from collections import defaultdict

from eval.benchmarks import Benchmark, Example, Request, pick_shots
from eval.data import fetch, read_jsonl
from eval.metrics import accuracy, f1_from_counts, parse_slots, slot_counts
from eval.models import Generation


class _Injongo(Benchmark):
    kind = "generate"
    max_shots = 40

    def _rows(self, language: str, split_file: str) -> list[Example]:
        path = fetch(self.cfg["dataset"], f"{self.dataset_code(language)}/{split_file}.jsonl",
                     self.cfg.get("revision"), self.data_root)
        out = []
        for i, row in enumerate(read_jsonl(path)):
            # The dataset's `example_id` is NOT unique outside `eng` (16 distinct values over 640
            # rows, 40 rows each), so ids here are row positions and the source id is kept as input.
            inputs = {"text": row["text"], "source_example_id": row["example_id"]}
            if row.get("raw"):  # eng subset only: the original-language utterance
                inputs["original_utterance"] = row["raw"]
            out.append(Example(id=f"{language}-{split_file}-{i:05d}", language=language,
                               inputs=inputs, reference=self._reference(row), group=row["intent"]))
        return out

    def _reference(self, row: dict) -> str:
        raise NotImplementedError

    def _load(self, language):
        return self._rows(language, self.cfg.get("eval_split", "test"))

    def _shot_pool(self, language: str) -> list[Example]:
        pool = self._rows(language, self.cfg.get("fewshot_split", "train"))
        if language == "eng":  # eng/train contains every eng/test utterance: never use those
            test_texts = {e.inputs["text"].strip().lower() for e in self.load("eng")}
            pool = [e for e in pool if e.inputs["text"].strip().lower() not in test_texts]
        return pool

    def _shots(self, ex: Example) -> list[Example]:
        return pick_shots(self._shot_pool(ex.language), self.shots, self.seed, distinct="group")


def _first_line(text: str) -> str:
    for line in text.strip().splitlines():
        if line.strip():
            return line.strip()
    return ""


class InjongoIntent(_Injongo):
    primary = "accuracy"
    template_id = "injongo-intent-v1"
    scoring = ("accuracy of the intent name extracted from the generation (exact match after "
               "normalisation, else the single intent name found as a whole token; none/ambiguous "
               "= wrong, flagged as a parse failure)")
    instruction = ("Classify the intent of the sentence. Choose exactly one of these intents: "
                   "{intents}. Output only the intent name.")

    def _reference(self, row):
        return row["intent"]

    def request(self, ex):
        intents = list(self.cfg["intents"])
        parts = [self.instruction.format(intents=", ".join(intents))]
        if self.shots:
            parts += [f"Sentence: {s.inputs['text']}\nOutput: {s.reference}" for s in self._shots(ex)]
        else:
            parts.append("Format example:\nSentence: Can you tell me the weather forecast for "
                         "today?\nOutput: weather")
        parts.append(f"Sentence: {ex.inputs['text']}\nOutput:")
        return Request("\n\n".join(parts), max_new_tokens=int(self.cfg.get("max_new_tokens", 24)),
                       stop=("\nSentence:",))

    def _extract(self, text: str) -> tuple[str | None, str]:
        labels = list(self.cfg["intents"])
        t = re.sub(r"^(output|intent)\s*:\s*", "", _first_line(text).lower())
        t = t.strip(" \t\"'`*.,;()[]")
        if t.replace(" ", "_") in labels:
            return t.replace(" ", "_"), "exact"
        # an intent name inside a longer answer; '_' counts as part of the name, so 'balance'
        # is not found inside 'bill_balance'
        hits = {m for m in labels if re.search(rf"(?<![a-z0-9_]){re.escape(m)}(?![a-z0-9_])", t)}
        if len(hits) == 1:
            return hits.pop(), "contained"
        return None, "ambiguous" if hits else "none"

    def score(self, ex, req, resp: Generation):
        pred, how = self._extract(resp.text)
        warnings = []
        if how in ("none", "ambiguous"):
            warnings.append(f"parse failure ({how}): no single intent name in the output")
        if how == "contained":
            warnings.append("intent name found inside longer output; counted as that intent")
        if resp.truncated:
            warnings.append("generation hit max_new_tokens")
        correct = pred == ex.reference
        return {
            "prediction": pred, "correct": correct, "value": 100.0 if correct else 0.0,
            "raw_output": resp.text,
            "note": f"extracted intent {pred!r} ({how}); reference {ex.reference!r}; "
                    f"{'correct' if correct else 'incorrect'}",
            "warnings": warnings, "detail": {"extraction": how},
        }

    def summarize(self, records):
        acc = accuracy([r["correct"] for r in records])
        groups = {}
        for g in sorted({r["group"] for r in records}):
            sub = [r for r in records if r["group"] == g]
            groups[g] = {"n": len(sub), "value": accuracy([r["correct"] for r in sub])}
        n_intents = len(self.cfg["intents"])
        return {"n": len(records), "primary": acc, "metrics": {"accuracy": acc}, "groups": groups,
                "extras": {"chance": 100.0 / n_intents,
                           "n_parse_failures": sum(r["detail"]["extraction"] in ("none", "ambiguous")
                                                   for r in records)}}


class InjongoSlots(_Injongo):
    primary = "slot_f1"
    template_id = "injongo-slots-v1"
    scoring = ("micro F1 over (slot label, value) pairs after the official `span_f1` parser; "
               "slot_f1_colon_safe additionally keeps values containing ':'")
    instruction = ("Extract the entities from the sentence. Use only these entity types: {slots}. "
                   'Write each as "TYPE: text" with the text exactly as it appears in the '
                   'sentence, and separate entities with " $$ ". If there are no entities, '
                   'output "$$".')

    def _reference(self, row):
        return row["target"]

    @staticmethod
    def _norm(text: str) -> str:
        """Single line, 'Output:' echo removed, '$$' separators spaced as ' $$ ', bare '$$' = none."""
        line = re.sub(r"^output\s*:\s*", "", _first_line(text), flags=re.IGNORECASE)
        parts = [p.strip() for p in re.split(r"\s*\$\$\s*", line)]
        return " $$ ".join(p for p in parts if p)

    def request(self, ex):
        parts = [self.instruction.format(slots=", ".join(self.cfg["slot_labels"]))]
        if self.shots:
            parts += [f"Sentence: {s.inputs['text']}\nOutput: {s.reference or '$$'}"
                      for s in self._shots(ex)]
        else:
            parts.append("Format example:\nSentence: John went to Paris and paid 100 dollars at an "
                         "Awater restaurant.\nOutput: PERSONAL_NAME: John $$ CITY_OR_PROVINCE: "
                         "Paris $$ MONEY: 100 $$ RESTAURANT_NAME: Awater")
        parts.append(f"Sentence: {ex.inputs['text']}\nOutput:")
        return Request("\n\n".join(parts), max_new_tokens=int(self.cfg.get("max_new_tokens", 160)),
                       stop=("\nSentence:",))

    def score(self, ex, req, resp: Generation):
        pred = self._norm(resp.text)
        tp, fp, fn, per = slot_counts(ex.reference, pred)
        tps, fps, fns, _ = slot_counts(ex.reference, pred, colon_safe=True)
        warnings = []
        if "\n" in resp.text.strip():
            warnings.append("multi-line output: only the first line was scored")
        if resp.truncated:
            warnings.append("generation hit max_new_tokens")
        # Exact match: every pair matched (also true when both sides are empty). Output that has
        # text but no parseable "TYPE: text" pair counts as "no entities" for F1, as in the
        # official scorer, but is not an exact match: the model did not answer in the format.
        unparseable = bool(pred) and not parse_slots(pred)
        exact = fp == 0 and fn == 0 and not unparseable
        if unparseable:
            warnings.append("output has no parseable 'TYPE: text' pair: treated as no entities "
                            "for F1 (official behaviour), not an exact match")
        value = 100.0 if exact else f1_from_counts(tp, fp, fn)
        known = set(self.cfg["slot_labels"])
        unknown = [lab for lab, _ in parse_slots(pred) if lab not in known]
        if unknown:
            warnings.append(f"label(s) outside the 23 INJONGO slot types: {sorted(set(unknown))}")
        return {
            "prediction": pred, "correct": exact, "value": value, "raw_output": resp.text,
            "note": (f"official parser: tp={tp} fp={fp} fn={fn}; colon-safe parser: tp={tps} "
                     f"fp={fps} fn={fns}. Corpus slot F1 pools these counts over all examples; "
                     f"this example's own F1 = {value:.0f}"),
            "warnings": warnings,
            "detail": {"tp": tp, "fp": fp, "fn": fn, "tp_safe": tps, "fp_safe": fps, "fn_safe": fns,
                       "per_label": per, "n_pred_pairs": len(parse_slots(pred)),
                       "n_unknown_label": len(unknown), "multiline": "\n" in resp.text.strip()},
        }

    def summarize(self, records):
        def pooled(prefix: str):
            tp = sum(r["detail"]["tp" + prefix] for r in records)
            fp = sum(r["detail"]["fp" + prefix] for r in records)
            fn = sum(r["detail"]["fn" + prefix] for r in records)
            return tp, fp, fn

        tp, fp, fn = pooled("")
        tps, fps, fns = pooled("_safe")
        per: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        for r in records:
            for label, c in r["detail"]["per_label"].items():
                for k in range(3):
                    per[label][k] += c[k]
        groups = {lab: {"n": c[0] + c[2], "value": f1_from_counts(*c)} for lab, c in sorted(per.items())}
        metrics = {
            "slot_f1": f1_from_counts(tp, fp, fn),
            "slot_f1_colon_safe": f1_from_counts(tps, fps, fns),
            "exact_match": accuracy([r["correct"] for r in records]),
        }
        return {"n": len(records), "primary": metrics["slot_f1"], "metrics": metrics, "groups": groups,
                "extras": {"gold_pairs_official": tp + fn, "gold_pairs_colon_safe": tps + fns,
                           "predicted_pairs": tp + fp,
                           # format drift that a low F1 alone would not explain:
                           "share_pred_pairs_unknown_label": (
                               100.0 * sum(r["detail"]["n_unknown_label"] for r in records)
                               / max(1, sum(r["detail"]["n_pred_pairs"] for r in records))),
                           "n_multiline_outputs": sum(r["detail"]["multiline"] for r in records)}}
