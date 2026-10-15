# Benchmarks: what is measured and how

Facts below were checked against the Hugging Face Hub and the data files on 2026-10-15 and are
re-checkable with `python -m eval.verify` (all 262 benchmark-language checks (FLORES counted once per direction) pass against
the pinned revisions). Revisions, licences, language maps and split sizes live in
[`configs/benchmarks.yaml`](../configs/benchmarks.yaml), the single source of truth. Every result
records the revision and a hash of the protocol it used.

All scores are 0-100, higher is better. "Overall" is the unweighted mean over languages.

## Method at a glance

| benchmark | what it measures | how the model is scored | shots (default) | primary metric | relation to the official procedure |
|---|---|---|---|---|---|
| **afrimmlu** | knowledge, 5 MMLU subjects | log-likelihood of answer letter A-D | 0 | accuracy | IrokoBench zero-shot, log-likelihood for open models; prompt is ours (they report the best of 5) |
| **afrixnli** | natural language inference | log-likelihood of the label word | 0 | accuracy (+ macro-F1, per-class recall) | as above |
| **flores200_en2x / x2en** | translation into / out of English | greedy generation | 0 | chrF++ (+ BLEU, spBLEU) | data and metrics are standard; the LLM prompt is ours (FLORES defines none) |
| **afrimgsm** | grade-school maths, chain of thought | greedy generation, final number | 8 (native worked solutions) | exact match | IrokoBench's metric; their answer parsing is unspecified, ours is described below |
| **belebele** | reading comprehension | log-likelihood of answer letter | 0 (only) | accuracy | accuracy as official; instruction wording follows the dataset card, not a verified template |
| **injongo_intent** | 40-way intent detection | greedy generation, intent name | 0 | accuracy | official LLM runs average 5 prompts at T=0.5; we use one prompt, greedy |
| **injongo_slots** | slot filling, 23 slot types | greedy generation, `LABEL: value $$ ...` | 5 | micro span-F1 | official `span_f1` parser reproduced; official prompts/few-shot sets are not |
| **sib200** | 7-way topic classification | log-likelihood of the category name | 0 | accuracy (+ macro-F1, per-class recall) | accuracy/F1 as in the paper; prompt is ours |

Choice tasks are **scored, not generated**: the model gets the prompt and the log-likelihood of each
allowed answer string is compared, so there is no parsing step to fail. Generation tasks are
greedy (no sampling) and keep the raw output next to the extracted prediction.

For chat models the prompt is wrapped in the tokenizer's chat template (recorded as `prompt_mode`
in `run.json`); raw (non-chat) models get the prompt as plain text. Few-shot examples are inlined
in the single user turn, drawn by a seeded sample from the benchmark's own few-shot split, and
are identical for every model.

### Diagnostics that travel with every choice score

* `chance` and `majority_class_rate`: the answer-letter and label distributions are skewed (e.g.
  AfriMMLU A 20.6% ... C 27.6%; Belebele option B 27.9%; SIB-200 science/technology 25%), so chance
  alone is not the floor.
* `mean_option_mass` / `share_low_option_mass`: the probability the model puts on *any* valid
  answer. Chat models often want to start with "The answer is ..." rather than a bare letter. If
  the mass is low, the argmax over the options is less trustworthy, and a base/SFT difference in
  answer *format* can masquerade as a difference in *ability*. Examples below 50% mass carry a
  warning. (Mass can exceed 100% by a few percent: bf16 noise, see below.)

## Per benchmark

### AfriMMLU: `masakhane/afrimmlu` (apache-2.0 on the dataset card)
IrokoBench (arXiv:2406.03368). 500 test questions per language over 5 subjects (elementary
mathematics, high-school geography, high-school microeconomics, international law, global facts;
100 each), 25 dev, 83 validation. 18 languages (incl. `eng`, `fra` references). Parallel across
languages. Template `afrimmlu-v1`. Per-subject scores are reported. **Limits:** answer letters are
skewed and identical in every language; 500 questions gives a ±4.4-point interval at 50%; five
subjects only.

### AfriXNLI: `masakhane/afrixnli` (apache-2.0)
IrokoBench. 600 test (200 per class, exactly balanced), 450 dev. 18 languages. Labels 0/1/2 =
entailment/neutral/contradiction. Template `afrixnli-v1`. Reports accuracy, macro-F1, per-class
recall and the prediction distribution (a model that always says "neutral" is visible). **Limits:**
summed label-word log-probs slightly favour short labels for raw models.

### FLORES-200: `facebook/flores` (cc-by-sa-4.0, gated: accept terms + `HF_TOKEN`)
Original FLORES-200 parquet release; `devtest` (1012 sentences) is evaluated (the official `test`
is hidden), `dev` (997) supplies few-shot examples. 46 African languages + French, in both
directions (two benchmarks: `flores200_en2x`, `flores200_x2en`). Template `flores200-v1`. Reports
corpus chrF++ (sacrebleu `CHRF(word_order=2)`), BLEU (13a) and spBLEU (FLORES-200 SentencePiece);
signatures are saved in `run.json`. The per-example value shown in sample reports is *sentence*
chrF++; the reported score is *corpus* chrF++, and `eval.compare` bootstraps the corpus score itself
(resampling sentences and recomputing chrF++ from sacrebleu's n-gram statistics), so its interval
is for the number in the table. Slot-F1 intervals likewise resample pooled (tp, fp, fn) counts.
**Limits:** BLEU 13a is unreliable for non-Latin scripts and agglutinative languages: read chrF++.
Some languages were translated from a pivot language, not English. The Hub card says the repository
is no longer updated: **FLORES+ (`openlanguagedata/flores_plus`) is a different, revised release and
is not substituted**; do not compare numbers across them. Prompt preambles ("Sure, here is...") are
kept in the prediction and flagged, so chatty models are penalised visibly, not silently trimmed.

### AfriMGSM: `masakhane/afrimgsm` (apache-2.0)
IrokoBench. 250 GSM8K test problems per language, 8 dev worked solutions (the Hub card calls this
split `train`, the file is `dev.tsv`). 19 languages incl. `vai`. Template `afrimgsm-v1`: instruction
plus 8 native-language worked solutions, generation capped at 512 new tokens. **Answer extraction:**
the last "answer is X"/"Answer: X" in the output, else the last number; thousands separators are
removed; match tolerance 1e-6. The fallback is flagged per example, and `n_parse_failures`,
`n_fallback_last_number` and `n_truncated` are in the metrics. **Limits:** 250 problems, so one
problem is 0.4 points; small models sit near the floor in most languages. **The 512-token
cap censors outputs:** for Gemma-4-E2B-it in isiZulu, 138 of 250 generations hit it (mostly long
English deliberation, not loops: 3 of 138 repeat), and only 2 of those 138 were right versus 25 of
the 112 that finished. Re-running with 1024 tokens (same model, same prompts) raised exact match
from 10.8 to 12.8 (+2.0, McNemar p = 0.06) and cut truncation to 50. So treat low AfriMGSM scores
as partly a length/format effect; `n_truncated` is stored with every result and the cap is part of
the protocol hash, so runs with different caps are flagged as non-comparable.

### Belebele: `facebook/belebele` (cc-by-sa-4.0)
900 questions per language over 488 FLORES-200 passages; only a test split. 31 languages (29 African
+ `eng`, `fra`). Template `belebele-v1`, zero-shot only (few-shot is deliberately not approximated:
the official settings draw examples from other datasets). Fully parallel; option distribution is
skewed (zul: 206/251/246/197).

### INJONGO: `masakhane/InjongoIntent` (licence conflict: apache-2.0 card, CC BY 4.0 paper)
Yu et al., ACL 2025 (arXiv:2502.09814). 17 languages (16 + `eng`), 40 intents, 23 slot types,
640 test utterances per language (622 `eng`, 638 `wol`), 16 per intent; 2,240 train. Two tasks,
two benchmarks:

* **injongo_intent**: generate the intent name; correct if it matches after normalisation (lowercase,
  strip, a single intent name found as a whole token). No match or two different matches is a
  flagged parse failure and counts as wrong. Per-intent accuracy is reported as the category view.
* **injongo_slots**: generate `LABEL: value $$ LABEL: value` (5-shot by default). Scored with the
  official `span_f1` logic (micro-F1 over (label, value) pairs, multiset matching). Reported as
  `slot_f1`, plus `slot_f1_colon_safe`, `exact_match`, per-label F1, the share of predicted pairs
  whose label is **outside the 23 INJONGO types**, and the count of multi-line outputs.
  Between 7% and 43% of test utterances have no slots; predicting nothing is correct for them.

**Dataset problems found while verifying (not fixed, only handled and documented):**

1. The Hub README is an unedited GSM8K template (wrong fields, wrong tables). The schema here was
   read from the data and the paper.
2. The `eng` subset is *not* English-native: it is English translations of utterances collected in
   the 16 languages (each row has the original in `raw`).
3. **`eng/train.jsonl` (1,779 rows) contains all 622 `eng/test.jsonl` utterances.** Anything trained
   on the Hub's `eng` train split has seen the `eng` test set. English few-shot examples here are
   drawn only from texts absent from the test file.
4. The official `span_f1` parser splits each pair on every `:` and silently drops values that
   contain one (`TIME: 6:30 a.m.`): 67 of 13,733 gold pairs (0.5%) in the test sets. `slot_f1`
   reproduces the official behaviour so numbers are comparable; the colon-safe variant is shown next
   to it.
5. `example_id` is not an identifier outside `eng`: each language has 16 distinct values over 640
   rows (40 rows share one). Joining predictions to the dataset by `example_id` silently merges
   examples. Here ids are row positions; the source id is kept as `source_example_id`. (Found when
   a paired comparison collapsed 640 examples to 16; every benchmark now rejects non-unique ids.)
6. Licence mismatch between card and paper: confirm before redistributing the data.

### SIB-200: `Davlan/sib200` (cc-by-sa-4.0)
Adelani et al. (arXiv:2309.07445). 204 test sentences per language (701 train, 99 dev) over 7
categories, 46 African languages + `eng`, `fra`. Template `sib200-v1`, zero-shot, category-name
log-likelihood. Sentences are FLORES-200 sentences. Reports accuracy, macro-F1, per-class recall.
Test labels are imbalanced (51 science/technology ... 17 geography; majority rate 25%).

## Contamination and leakage

No benchmark here has had a contamination *audit*. What is known, per benchmark, is in the
`contamination:` field of `benchmarks.yaml`; the main points:

* AfriMMLU / AfriXNLI / AfriMGSM are translations of public English benchmarks (MMLU, XNLI,
  GSM8K); the translations are public on the Hub.
* **FLORES-200, Belebele and SIB-200 share source text** (Belebele passages and SIB-200 sentences
  come from FLORES-200). Training on FLORES, e.g. for translation, contaminates all three.
* The INJONGO `eng` train/test overlap above.

`python -m eval.contamination` screens a training set for verbatim/near-verbatim reuse of test text
(13-word n-grams; fields of 6-12 words are matched as whole phrases, which can also match by
chance, so each flag stores its evidence). It is a screening tool: it cannot see paraphrase, translated test items, other
sources of the same text, or pretraining data, so "0 flagged" is not evidence of a clean benchmark.

## Numerical noise floor (measured)

Choice scores depend slightly on batch shape in bf16 (same prompt alone vs in a batch: up to ~0.5
nats in a summed log-prob; in float32 the difference is below 1e-4). Measured on Gemma-4-E2B-it,
AfriMMLU / AfriXNLI / Belebele / SIB-200, languages eng + zul + xho, 150 examples each (450 per
benchmark): bf16 at batch 16 and at batch 4 versus float32 moved accuracy by between -0.4 and
+1.1 points. **Treat differences under about 1 point as numerical noise** unless you re-run with
the same `batch_size` and dtype for both models (the runner does, and records both). Set
`dtype: float32` in `models.yaml` to remove the effect (about twice the memory).
