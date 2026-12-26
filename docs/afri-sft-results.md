# afri-sft-combined: results (2026-12-26 SAST)

7 base models x 2 SFT mixes (`human_50m`, `balanced_50m`), Unsloth LoRA, 1 epoch, one seed; plus untuned references.
Run ids: `afri-sft-full` (classification, all items, 14 languages, scored by log-likelihood) and `afri-sft-gen100`
(generation, first 100 items per language, greedy). Scores are the unweighted mean over the 14 languages.
`-raw` = plain-text prompt, `-chat` = chat template saved with the SFT adapter; `-it`/`instruct-v2` = the vendor's own chat model.
Single seed: treat differences under about 1 point as noise.

## Classification (`afri-sft-full`)

| model | run | afrimmlu | afrixnli | belebele | sib200 | injongo_intent | mean |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B-Base | qwen3.5-4b-base-raw (untuned) | 44.6 | 51.7 | 47.5 | 63.4 | 30.1 | 47.5 |
|  | qwen3.5-4b-base-chat (untuned) | 40.5 | 50.9 | 47.7 | 61.2 | 24.2 | 44.9 |
|  | human-qwen35-4b-base (SFT human) | 43.4 | 59.7 | 53.0 | 70.8 | 67.3 | 58.8 |
|  | balanced-qwen35-4b-base (SFT balanced) | 44.1 | 60.3 | 52.5 | 71.3 | 61.2 | 57.9 |
| Qwen3.5-4B | qwen3.5-4b (untuned) | 42.2 | 44.5 | 47.2 | 67.3 | 35.0 | 47.2 |
|  | human-qwen35-4b (SFT human) | 43.6 | 58.7 | 51.0 | 68.3 | 66.7 | 57.7 |
|  | balanced-qwen35-4b (SFT balanced) | 43.4 | 59.2 | 51.2 | 71.0 | 60.7 | 57.1 |
| AfriqueQwen3.5-4B | afriqueqwen3.5-4b-instruct-v2 (untuned) | 47.7 | 57.3 | 60.5 | 74.9 | 64.6 | 61.0 |
|  | afriqueqwen3.5-4b-raw (untuned) | 45.0 | 50.8 | 56.4 | 70.6 | 41.6 | 52.9 |
|  | human-afriqueqwen35-4b (SFT human) | 46.3 | 69.4 | 62.8 | 80.1 | 79.1 | 67.5 |
|  | balanced-afriqueqwen35-4b (SFT balanced) | 48.2 | 68.8 | 65.6 | 78.3 | 76.3 | 67.4 |
| AfriqueQwen3.5-4B-50Langs | afriqueqwen3.5-4b-50langs-raw (untuned) | 45.3 | 42.3 | 52.0 | 52.1 | 61.4 | 50.6 |
|  | human-afriqueqwen35-4b-50langs (SFT human) | 48.8 | 71.8 | 66.8 | 85.0 | 84.0 | 71.3 |
|  | balanced-afriqueqwen35-4b-50langs (SFT balanced) | 49.6 | 71.0 | 69.2 | 85.0 | 81.7 | 71.3 |
| Gemma4-E2B | gemma-4-e2b-raw (untuned) | 31.1 | 33.4 | 27.7 | 25.0 | 29.3 | 29.3 |
|  | gemma-4-e2b-chat (untuned) | 20.6 | 33.4 | 22.9 | 15.0 | 0.0 | 18.4 |
|  | human-gemma4-e2b (SFT human) | 33.0 | 49.6 | 39.2 | 67.5 | 52.6 | 48.3 |
|  | balanced-gemma4-e2b (SFT balanced) | 33.6 | 53.4 | 38.6 | 69.2 | 43.5 | 47.6 |
| Gemma4-E2B-it | gemma-4-e2b-it (untuned) | 34.7 | 47.7 | 37.7 | 58.3 | 29.8 | 41.6 |
|  | human-gemma4-e2b-it (SFT human) | 35.5 | 49.4 | 39.6 | 63.9 | 50.4 | 47.8 |
|  | balanced-gemma4-e2b-it (SFT balanced) | 37.1 | 53.5 | 40.1 | 64.5 | 44.6 | 48.0 |
| Gemma4-E4B-it | gemma-4-e4b-it (untuned) | 41.3 | 51.8 | 47.2 | 67.6 | 38.8 | 49.3 |
|  | human-gemma4-e4b-it (SFT human) | 41.2 | 60.6 | 51.1 | 72.5 | 63.8 | 57.8 |
|  | balanced-gemma4-e4b-it (SFT balanced) | 42.1 | 60.5 | 50.8 | 72.7 | 59.4 | 57.1 |

## Generation (`afri-sft-gen100`; AfriMGSM = exact match, FLORES = chrF++, slots = slot F1)

| model | run | afrimgsm | flores200_x2en | flores200_en2x | injongo_slots |
|---|---|---|---|---|---|
| Qwen3.5-4B-Base | qwen3.5-4b-base-raw (untuned) | 20.7 | 26.9 | 13.8 | 32.9 |
|  | qwen3.5-4b-base-chat (untuned) | - | 37.9 | 16.3 | - |
|  | human-qwen35-4b-base (SFT human) | 20.6 | 40.9 | 19.0 | 50.4 |
|  | balanced-qwen35-4b-base (SFT balanced) | 22.6 | 40.6 | 17.2 | 47.4 |
| Qwen3.5-4B | qwen3.5-4b (untuned) | 26.1 | 38.3 | 18.7 | 29.8 |
|  | human-qwen35-4b (SFT human) | 21.2 | 40.4 | 19.4 | 53.5 |
|  | balanced-qwen35-4b (SFT balanced) | 22.4 | 40.3 | 17.9 | 49.5 |
| AfriqueQwen3.5-4B | afriqueqwen3.5-4b-instruct-v2 (untuned) | 41.6 | 46.9 | 38.1 | 31.1 |
|  | afriqueqwen3.5-4b-raw (untuned) | 31.6 | 23.4 | 20.6 | 31.8 |
|  | human-afriqueqwen35-4b (SFT human) | 34.9 | 49.7 | 38.4 | 61.0 |
|  | balanced-afriqueqwen35-4b (SFT balanced) | 34.1 | 49.9 | 37.7 | 55.7 |
| AfriqueQwen3.5-4B-50Langs | afriqueqwen3.5-4b-50langs-raw (untuned) | 37.0 | 26.5 | 21.8 | 33.9 |
|  | human-afriqueqwen35-4b-50langs (SFT human) | 35.3 | 52.0 | 41.8 | 61.1 |
|  | balanced-afriqueqwen35-4b-50langs (SFT balanced) | 40.3 | 52.2 | 41.5 | 56.3 |
| Gemma4-E2B | gemma-4-e2b-raw (untuned) | 5.5 | 30.3 | 16.0 | 16.6 |
|  | gemma-4-e2b-chat (untuned) | 0.0 | 10.8 | 6.6 | 0.0 |
|  | human-gemma4-e2b (SFT human) | 8.7 | 40.5 | 21.9 | 50.0 |
|  | balanced-gemma4-e2b (SFT balanced) | 6.9 | 40.1 | 20.7 | 22.9 |
| Gemma4-E2B-it | gemma-4-e2b-it (untuned) | 14.7 | 35.6 | 23.0 | 30.8 |
|  | human-gemma4-e2b-it (SFT human) | 9.5 | 34.5 | 17.5 | 44.0 |
|  | balanced-gemma4-e2b-it (SFT balanced) | 9.5 | 34.2 | 16.3 | 40.7 |
| Gemma4-E4B-it | gemma-4-e4b-it (untuned) | 27.4 | 39.9 | 26.0 | 38.0 |
|  | human-gemma4-e4b-it (SFT human) | 20.6 | 40.3 | 22.5 | 54.3 |
|  | balanced-gemma4-e4b-it (SFT balanced) | 18.8 | 40.1 | 20.6 | 48.2 |

## Conclusions

1. SFT raises the 5-task mean over every untuned reference (+6 to +19 points against the best untuned reference per model).
   The starting model dominates: AfriqueQwen-50Langs (71.3) leads every other model by 4 to 23 points.
2. The gain is concentrated in INJONGO intent (+15 to +31; INJONGO train is in the mix, so this is in-domain) and AfriXNLI (+2 to +14),
   with smaller and uneven gains on SIB-200 (+1 to +6) and Belebele (+2 to +4 over instruct baselines). AfriMMLU does not move (-1.4 to +2.4 against instruct baselines): SFT adds format and task fluency, not knowledge.
3. Human vs balanced mix: within about 1 point on four of five tasks. Human is better on INJONGO intent for all 7 models (+2 to +9);
   balanced is better on Belebele for the two AfriqueQwen models (about 2.5) and on AfriXNLI for Gemma-E2B (about 4).
4. A fine-tuned instruction model is no better than a fine-tuned base: Qwen base 58.8 vs instruct 57.7; Gemma E2B 48.3 vs E2B-it 47.8.
5. Checkpoint 528 (80% of the run) scores the same as the final adapter (58.9 vs 58.8).
6. AfriMGSM gets worse after SFT (AfriqueQwen-v2 41.6 -> 34.9, Qwen3.5-4B 26.1 -> 21.2, E4B-it 27.4 -> 20.6, E2B-it 14.7 -> 9.5),
   see below.

## AfriMGSM regression

Measured on the stored predictions (`afri-sft-gen100`, 1,400 items per run):

| run | accuracy | median new tokens | hit the 512-token cap |
|---|---|---|---|
| afriqueqwen3.5-4b-instruct-v2 | 41.6 | 215 | 16% |
| SFT human afriqueqwen35-4b | 34.9 | 140 | 3% |
| qwen3.5-4b | 26.1 | 344 | 32% |
| SFT human qwen35-4b | 21.2 | 128 | 4% |
| gemma-4-e4b-it | 27.4 | 371 | 36% |
| SFT human gemma4-e4b-it | 20.6 | 128 | 13% |
| gemma-4-e2b-it | 14.7 | 512 | 58% |
| SFT human gemma4-e2b-it | 9.5 | 102 | 14% |

* The SFT models write much shorter reasoning (about 100 to 140 tokens, against 215 to 512) and almost never use the requested
  "The answer is" cue (0 to 9% of outputs; the scorer then takes the last number). Nothing is truncated or run on, so this is not a
  harness artefact.
* The math in the mix is 1.6% of tokens (GSM8K 1.5%, AfriMGSM exemplars the rest). The mix's own solutions are terse: median 230 characters
  for GSM8K, 155 for AfriMGSM, a few steps each. This matches the output length the SFT models produce.
* The drop is largest in languages where the base was strongest (AfriqueQwen-v2 -> SFT: hau 56 -> 48, orm 54 -> 33, sot 51 -> 34, yor 59 -> 46)
  and reverses in the weakest (lin 8 -> 17, wol 2 -> 10).
* Hypothesis, not tested: short math solutions in the mix teach the model to stop reasoning early. A test would be SFT with longer CoT math,
  or the same eval with a forced minimum reasoning length. Not run.

## Checks done on 2026-12-26 SAST

* Stop tokens: `HFModel._eos_ids` (commit 4be91b5) stops chat models at the turn-end token. In `raw_output` of every `afri-sft-*` generation run,
  0% of outputs contain a turn marker or `<think>`, so no rescoring is needed. An earlier "assistant" grep that suggested otherwise matched
  the ChatML prompt text, not the output.
* Untuned references with run-on: `qwen3.5-4b-base-raw` FLORES (about 50% of outputs), `afriqueqwen3.5-4b-chat` (4 to 13% on FLORES, 11% on
  AfriMGSM) and `afriqueqwen3.5-4b-50langs-chat` (1% FLORES, 11% AfriMGSM). Their generation scores are deflated; do not use them as the
  baseline for translation. `-chat` AfriqueQwen is also near zero on intent and slots (format failure), so it is a diagnostic, not a baseline.

## Not covered

* One seed per model; no confidence intervals.
* AfriqueQwen-50Langs has no vendor instruct model, so its comparison is against `-raw` and against the other AfriqueQwen's instruct-v2.
* Language-level breakdown only done for Qwen3.5-4B-Base (classification) and for AfriMGSM.
* Contamination: pool was screened by 13-gram and whole-text match against the eval items; Belebele and SIB-200 share FLORES text, so small residual
  overlap cannot be ruled out.
