# Benchmark coverage by language

`x` = the dataset ships this language; `n/a` = it does not (so no result can exist).

| lang | afrimmlu | afrixnli | afrimgsm | flores200_en2x | flores200_x2en | belebele | injongo_intent | injongo_slots | sib200 |
|---|---|---|---|---|---|---|---|---|---|
| afr | n/a | n/a | n/a | x | x | x | n/a | n/a | x |
| amh | x | x | x | x | x | x | x | x | x |
| ary | n/a | n/a | n/a | x | x | x | n/a | n/a | x |
| arz | n/a | n/a | n/a | x | x | x | n/a | n/a | x |
| bam | n/a | n/a | n/a | x | x | x | n/a | n/a | x |
| bem | n/a | n/a | n/a | x | x | n/a | n/a | n/a | x |
| dik | n/a | n/a | n/a | x | x | n/a | n/a | n/a | x |
| eng | x | x | x | n/a | n/a | x | x | x | x |
| ewe | x | x | x | x | x | n/a | x | x | x |
| fon | n/a | n/a | n/a | x | x | n/a | n/a | n/a | x |
| fra | x | x | x | x | x | x | n/a | n/a | x |
| fuv | n/a | n/a | n/a | x | x | x | n/a | n/a | x |
| hau | x | x | x | x | x | x | x | x | x |
| ibo | x | x | x | x | x | x | x | x | x |
| kab | n/a | n/a | n/a | x | x | n/a | n/a | n/a | x |
| kam | n/a | n/a | n/a | x | x | n/a | n/a | n/a | x |
| kbp | n/a | n/a | n/a | x | x | n/a | n/a | n/a | x |
| kea | n/a | n/a | n/a | x | x | x | n/a | n/a | x |
| kik | n/a | n/a | n/a | x | x | n/a | n/a | n/a | x |
| kin | x | x | x | x | x | x | x | x | x |
| kmb | n/a | n/a | n/a | x | x | n/a | n/a | n/a | x |
| kon | n/a | n/a | n/a | x | x | n/a | n/a | n/a | x |
| lin | x | x | x | x | x | x | x | x | x |
| lua | n/a | n/a | n/a | x | x | n/a | n/a | n/a | x |
| lug | x | x | x | x | x | x | x | x | x |
| luo | n/a | n/a | n/a | x | x | x | n/a | n/a | x |
| mos | n/a | n/a | n/a | x | x | n/a | n/a | n/a | x |
| nso | n/a | n/a | n/a | x | x | x | n/a | n/a | x |
| nus | n/a | n/a | n/a | x | x | n/a | n/a | n/a | x |
| nya | n/a | n/a | n/a | x | x | x | n/a | n/a | x |
| orm | x | x | x | x | x | x | x | x | x |
| plt | n/a | n/a | n/a | x | x | x | n/a | n/a | x |
| run | n/a | n/a | n/a | x | x | n/a | n/a | n/a | x |
| sag | n/a | n/a | n/a | x | x | n/a | n/a | n/a | x |
| sna | x | x | x | x | x | x | x | x | x |
| som | n/a | n/a | n/a | x | x | x | n/a | n/a | x |
| sot | x | x | x | x | x | x | x | x | x |
| ssw | n/a | n/a | n/a | x | x | x | n/a | n/a | x |
| swa | x | x | x | x | x | x | x | x | x |
| tir | n/a | n/a | n/a | x | x | x | n/a | n/a | x |
| tsn | n/a | n/a | n/a | x | x | x | n/a | n/a | x |
| tso | n/a | n/a | n/a | x | x | x | n/a | n/a | x |
| twi | x | x | x | x | x | n/a | x | x | x |
| umb | n/a | n/a | n/a | x | x | n/a | n/a | n/a | x |
| vai | n/a | n/a | x | n/a | n/a | n/a | n/a | n/a | n/a |
| wol | x | x | x | x | x | x | x | x | x |
| xho | x | x | x | x | x | x | x | x | x |
| yor | x | x | x | x | x | x | x | x | x |
| zul | x | x | x | x | x | x | x | x | x |
| **languages** | **18** | **18** | **19** | **47** | **47** | **31** | **17** | **17** | **48** |

## Most-covered languages: examples per task and per task category

Added 2026-12-07. Counts are the evaluation split of each benchmark (`test`, FLORES `devtest`),
loaded through the harness's own loaders at the pinned revisions in `configs/benchmarks.yaml`.

### Which languages

Ranked by how many of the 9 benchmarks ship the language. **14 languages tie for first place with
all 9**, so there is no clean top 10; all 14 are listed:

amh, hau, ibo, kin, lin, lug, orm, sna, sot, swa, wol, xho, yor, zul

Next come ewe and twi (8: no Belebele), then eng and fra (7: eng is the FLORES pivot so has no FLORES
task, fra has no INJONGO). The day-2 zero-shot baselines (`results/2026-12-03_day2_zero-shot-baselines`)
used 10 of the 14 (amh, hau, ibo, kin, sna, swa, wol, xho, yor, zul); **lin, lug, orm and sot are
fully covered but appear in no run in this repo** (the
`pilot-zul-eng` run covers zul and eng only).

### Running the 14

The list is the `full-coverage-14` set in `configs/language_sets.yaml`. A test fails if any
benchmark stops shipping one of the languages.

```bash
python -m eval.runner --model gemma-4-e2b-it afirka-sft --language-set full-coverage-14 --run-id full14-1
python -m eval.runner --model afirka-sft --language-set full-coverage-14 --run-id full14-1 --resume   # after an interruption
python -m eval.compare --baseline gemma-4-e2b-it --candidate afirka-sft --run full14-1 --by-language
```

Wall time, scaled from the isiZulu timings in the README (one A100, all nine benchmarks): about
7.5 h for the base model and 15.5 h for the SFT LoRA. Add `--limit 50` for a quick pass first.

### How "sufficient" is judged

The yardstick is the 95% confidence interval of one score, worst case (accuracy 50%):
±1.96·√(0.25/n) × 100.

| verdict | half-width | n needed |
|---|---|---|
| **enough** | ±5 points or tighter | ≥ 385 |
| **marginal**: only large effects are readable | ±5 to ±10 | 97-384 |
| **too small**: report, do not draw conclusions | wider than ±10 | < 97 |

A base-vs-SFT difference on the same items is paired and is usually tighter than this: the
"measured" column shows the 95% CI of Δ that `eval.compare` produced for isiZulu in
`results/compare-pilot-zul-eng.md` (two candidate models vs gemma-4-e2b-it).

### Per language and task

The 14 languages have the same test sizes, with one exception: wol has 638 INJONGO utterances, not 640.

| task | n per language | 95% CI, one score | measured zul Δ CI | language-level verdict |
|---|---:|---:|---:|---|
| afrimmlu | 500 | ±4.4 | ±3.7 to ±4.6 | enough |
| afrixnli | 600 | ±4.0 | ±3.4 to ±5.1 | enough |
| flores200_en2x | 1012 sentences | (chrF++) | ±0.9 to ±1.0 | enough |
| flores200_x2en | 1012 sentences | (chrF++) | ±0.6 to ±1.0 | enough |
| afrimgsm | 250 | ±6.2 | ±3.4 to ±4.0 | **marginal** (one problem = 0.4 points; most languages sit near the floor) |
| belebele | 900 questions, 488 passages | ±3.3 | ±2.7 to ±3.3 | enough (questions on one passage are not independent, so the real interval is somewhat wider) |
| injongo_intent | 640 (wol 638) | ±3.9 | ±3.4 to ±3.7 | enough |
| injongo_slots | 640 utterances, 449-983 gold slot pairs | (span-F1) | ±2.9 to ±3.6 | enough, except **sot is marginal** (see below) |
| sib200 | 204 | ±6.9 | ±4.5 to ±7.1 | **marginal** |

Total per language: 5,758 test examples (wol 5,754). The language-level gap is AfriMGSM and
SIB-200: a 3-point change on either is within noise for a single language.

### Per task category

The 9 benchmarks group into 7 task categories. The harness does not average scores across
benchmarks, so a category's evidence is its benchmarks taken together, not one pooled score.

| category | benchmarks | items per language | how it is scored | item source | verdict |
|---|---|---:|---|---|---|
| knowledge (multiple-choice QA) | afrimmlu | 500 | answer-letter log-likelihood | translated MMLU, 5 subjects | **enough items, narrow:** one dataset, one prompt, five subjects |
| natural language inference | afrixnli | 600 | label-word log-likelihood | translated XNLI | **enough items, narrow:** one dataset |
| mathematical reasoning | afrimgsm | 250 | 8-shot generation, final number | translated GSM8K | **weakest category:** one dataset, marginal size (±6.2), near the floor in most languages |
| reading comprehension | belebele | 900 questions on 488 passages | answer-letter log-likelihood | FLORES passages | **enough**; one dataset, and it shares text with FLORES and SIB-200 |
| translation | flores200_en2x, flores200_x2en | 2,024 (1,012 per direction) | generation, chrF++ | FLORES-200 (Wikimedia text translated from English or a pivot language) | **enough**; both directions come from one dataset |
| text classification | injongo_intent, sib200 | 844 (640 intent + 204 topic) | intent by generation, topic by log-likelihood | intent: written in each language; topic: FLORES sentences | **enough** for intent, **marginal** for topic (±6.9) |
| information extraction | injongo_slots | 640 utterances (449-983 slot values) | 5-shot generation, span-F1 | written in each language | **enough**, except **sot is marginal** (43% of its utterances have no slot) |

Items per language and category. The only differences between languages are wol's 638 INJONGO
utterances, and the slot values behind extraction (see the per-task table).

| lang | knowledge | NLI | maths | reading | translation | classification | extraction | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| amh | 500 | 600 | 250 | 900 | 2,024 | 844 | 640 | 5,758 |
| hau | 500 | 600 | 250 | 900 | 2,024 | 844 | 640 | 5,758 |
| ibo | 500 | 600 | 250 | 900 | 2,024 | 844 | 640 | 5,758 |
| kin | 500 | 600 | 250 | 900 | 2,024 | 844 | 640 | 5,758 |
| lin | 500 | 600 | 250 | 900 | 2,024 | 844 | 640 | 5,758 |
| lug | 500 | 600 | 250 | 900 | 2,024 | 844 | 640 | 5,758 |
| orm | 500 | 600 | 250 | 900 | 2,024 | 844 | 640 | 5,758 |
| sna | 500 | 600 | 250 | 900 | 2,024 | 844 | 640 | 5,758 |
| sot | 500 | 600 | 250 | 900 | 2,024 | 844 | 640 | 5,758 |
| swa | 500 | 600 | 250 | 900 | 2,024 | 844 | 640 | 5,758 |
| wol | 500 | 600 | 250 | 900 | 2,024 | 842 | 638 | 5,754 |
| xho | 500 | 600 | 250 | 900 | 2,024 | 844 | 640 | 5,758 |
| yor | 500 | 600 | 250 | 900 | 2,024 | 844 | 640 | 5,758 |
| zul | 500 | 600 | 250 | 900 | 2,024 | 844 | 640 | 5,758 |
| **all 14** | **7,000** | **8,400** | **3,500** | **12,600** | **28,336** | **11,814** | **8,958** | **80,608** |

What the categories show:

* **Every category except text classification rests on a single dataset**, and translation's two
  directions share one. A score change in a category is therefore a change on one test set and one
  prompt, not evidence about the skill in general.
* **Only INJONGO (intent, slots) is written natively in each language.** Knowledge, NLI and maths
  are translations of English benchmarks. Reading comprehension, translation and topic
  classification all draw on FLORES text, so one contamination source (training on FLORES)
  affects three of the seven categories.
* **Generation is tested in maths, translation, extraction and intent detection.**
  Knowledge, NLI, reading and topic are scored by log-likelihood, so they don't test whether the
  model can produce the answer in the right format.
* **Not covered at all:** open-ended generation other than translation (summaries, answers, dialogue)
  and the items the README lists as not implemented (language ID, code-switching, dialect).

### Gaps to act on

1. **Mathematical reasoning is the least-evaluated category:** 250 items, one dataset, mostly at the
   floor. Report AfriMGSM and SIB-200 with their intervals and do not rank languages on them.
2. **Six of seven categories have one dataset each.** Adding a second benchmark is what would make
   knowledge, NLI, reading or extraction claims robust; more items from the same dataset would not.
3. **sot extraction is the thinnest language-category pair:** 276 of 640 utterances have no slot,
   leaving 449 slot values (other languages: 683-983). See [example A](#a-sot-slot-filling).
4. **Within-task breakdowns are too small:** per-intent (16 items), per-topic (17-51) and most
   per-slot-type scores are noise at the language level. See [example B](#b-within-task-breakdowns).
5. **Runs lag the coverage.** lin, lug, orm and sot are in no run in this repo. The day-2 baselines scored
   FLORES+ on the first 300 devtest sentences, not all 1,012, so their FLORES numbers are noisier
   than the table above, and their INJONGO jobs had not finished when the report was written.

### Examples for gaps 3 and 4

#### A. sot slot filling

An utterance with nothing to extract has an empty gold answer. sot has many more of these than
other languages (examples from the test set):

| lang | utterance | gold slots |
|---|---|---|
| sot | *nka rata ho seta alamo ya 11h00* ("set an alarm for 11:00") | `TIME: 11h00` |
| sot | *ke seta jwang alamo* ("how do I set an alarm") | none |
| sot | *Ke nako e feng e maleba ya ho tsoha o rapele?* ("what's a good time to wake up and pray?") | none |
| swa | *weka kengele ya saa 12:15 mchana … mgahawa wa kitisa* | `TIME`, `MEAL_PERIOD`, `RESTAURANT_NAME` |

| | sot | swa | other 12 languages |
|---|---:|---:|---:|
| utterances with no slot (of 640) | 276 (43%) | 57 | 65-171 |
| gold slot values | 449 | 953 | 683-983 |
| `book_flight` utterances with no slot (of 16) | 4 | 0 | |
| DATE values | 18 | 160 | 72-191 |

The sot slot score therefore has about half the evidence of swa's. It also rewards empty output more:
a model that extracts nothing is still right on 43% of sot utterances. Check a sot slot-filling
change against other languages before trusting it.

#### B. Within-task breakdowns

| breakdown | items per language | one item is worth | 95% CI of one score |
|---|---:|---:|---:|
| INJONGO intent | 16 | 6.25 points | ±24.5 |
| SIB-200 geography (smallest topic) | 17 | 5.9 points | ±23.8 |
| SIB-200 science/technology (largest topic) | 51 | 2.0 points | ±13.7 |

zul pilot, gemma-4-e2b-it (base) vs afriinstruct-qlora-1k (candidate), `results/pilot-zul-eng`:

| breakdown | items | base | candidate | apparent change | in items |
|---|---:|---:|---:|---:|---|
| SIB-200 geography | 17 | 47.1 | 64.7 | +17.6 | 8 → 11 right |
| SIB-200 politics | 30 | 90.0 | 83.3 | -6.7 | 27 → 25 right |
| intent `car_rental` | 16 | 37.5 | 81.2 | +43.7 | 6 → 13 right |
| intent `meal_suggestion` | 16 | 62.5 | 31.2 | -31.3 | 10 → 5 right |
| **SIB-200, all 204 items** | 204 | 65.2 | 67.6 | +2.5 | 95% CI of Δ: -2.0 to +6.9 |

The +17.6 on geography is 3 sentences; the whole task shows no detectable change. Use the
breakdowns to find examples to read, not as results. To compare intents, pool each intent over the
INJONGO languages (224 utterances over the 14, ±6.5). Pooling does not help SIB-200: its languages
are translations of the same sentences, so pooled geography is the same 17 sentences 14 times.
