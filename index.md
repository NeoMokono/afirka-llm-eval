---
title: Afirka-SFT status update, 10 Dec 2026
---

# Afirka-SFT status update, 10 Dec 2026

10 December 2026 · status at 12:40 SAST · questions and queue plan updated 13:30 SAST

## Summary

All 14 SFT runs are trained (7 models × 2 mixes), and 12 of them are fully evaluated. The remaining evals, the untuned baselines and the generation reruns finish by about 01:00 SAST on 11 Dec.

- **Best model:** AfriqueQwen3.5-4B-50Langs + SFT leads on every benchmark. It averages 68 on the four general benchmarks, against 56–57 for Qwen3.5-4B and Gemma4-E4B-it.
- **Human vs balanced mix:** no meaningful difference on the general benchmarks (the gap is at most 1.7 points). The human mix is better on INJONGO intent in all 6 models evaluated so far, by 2–9 points.
- **SFT effect:** so far we can only measure it for Qwen3.5-4B-Base, the one model with an untuned baseline in this harness. SFT gains 3–10 points on classification and 43 points on INJONGO intent. Baselines for the other models run tonight.
- **Generation scores for 4 adapters need a rerun.** Qwen3.5-4B-Base and AfriqueQwen3.5-4B (both mixes) were scored before an eval-harness stop-token bug was fixed. Their FLORES numbers below are provisional rescores.

## Questions the experiments answer

Five of the seven questions have an answer on classification. Generation answers wait on the reruns and the Gemma4-E4B-it evals. Averages are over AfriMMLU, AfriXNLI, Belebele and SIB-200, given as human mix / balanced mix.

| # | Question | Comparison | Status | Current answer |
| --- | --- | --- | --- | --- |
| 1 | Does training only on human-annotated data beat a balanced mix of the same size? | human_50m vs balanced_50m, 50M tokens each, on all 7 models | Partly answered | No difference on the general benchmarks: at most 1.7 points, within single-seed noise. The human mix's INJONGO lead comes from it holding twice the INJONGO training data (11.1% vs 5.0%). Generation waits on the reruns. |
| 2 | Which starting model gives the best African SFT model? | 7 models, one SFT recipe | Answered on classification | AfriqueQwen3.5-4B-50Langs, ahead on every benchmark (68.1 / 68.7 average). Gemma4-E4B-it generation is still running. |
| 3 | Does African continued pretraining still help after SFT? | AfriqueQwen3.5-4B and AfriqueQwen3.5-4B-50Langs vs Qwen3.5-4B-Base | Answered | Yes: 8–12 points higher on average, and 10–17 points higher on Belebele. |
| 4 | Does covering more languages in continued pretraining help? | AfriqueQwen3.5-4B-50Langs vs AfriqueQwen3.5-4B | Answered | Yes: 3.5 points higher on average and ahead on every benchmark. FLORES en→x is 6 points higher on the human mix (provisional). |
| 5 | Should SFT start from the base or the instruct checkpoint? | Gemma4-E2B vs Gemma4-E2B-it; Qwen3.5-4B-Base vs Qwen3.5-4B | Answered | It makes no difference: the pairs end within 0.2 points (Gemma) and 1.3 points (Qwen) of each other. |
| 6 | How much does model size matter within Gemma 4? | Gemma4-E4B-it vs Gemma4-E2B-it | Partly answered | E4B-it is 8–9 points higher on classification (56.4 / 56.5 vs 47.1 / 48.8). Generation is still running. |
| 7 | How much does SFT add over the untuned model? | Each SFT'd model vs the same model untuned, same harness and prompt | Open (1 of 7 measured) | Qwen3.5-4B-Base gains 3–10 points on classification. The other six wait on tonight's baselines. |

## Progress against the plan

The queue runs one model at a time: both mixes train in parallel (one per GPU), then both adapters are evaluated. A model pair takes 4–7 hours end to end. Status at 12:40 SAST, 10 Dec:

| Queue item | Training (both mixes) | Classification eval | Generation eval |
| --- | --- | --- | --- |
| Qwen3.5-4B-Base | Done, 9 Dec | Done | Done, but before the fix: **rerun queued** |
| AfriqueQwen3.5-4B | Done, 9 Dec | Done | Done, but before the fix: **rerun queued**; also fills the missing AfriMGSM Amharic (human mix) |
| Gemma4-E2B | Done, 9 Dec | Done | Done |
| Gemma4-E2B-it | Done, 9 Dec | Done | Done |
| Qwen3.5-4B | Done, 10 Dec | Done | Done |
| AfriqueQwen3.5-4B-50Langs | Done, 10 Dec | Done | Done |
| Gemma4-E4B-it | Done, 10 Dec | Running, 13 of 14 languages on the last benchmark | Next, about 3–4 h |
| Untuned baselines: gemma-4-e2b-it, qwen3.5-4b, afriqueqwen3.5-4b-instruct-v2, gemma-4-e4b-it | n/a | Queued after the reruns | Queued after the reruns |

Expected order, times rough, in SAST:

1. Gemma4-E4B-it evals finish, about 16:00–17:00.
2. Generation reruns for Qwen3.5-4B-Base and AfriqueQwen3.5-4B, about 17:00–19:30.
3. The four untuned baselines, about 19:30 on 10 Dec to 01:00 on 11 Dec.

The baselines moved behind the reruns because the original queue stops when free disk space falls under 40 GB, and only 37 GB is free. A second queue with a 20 GB limit picks up both the reruns and the baselines. The only download left is AfriqueQwen3.5-4B-Instruct-v2, about 10 GB.

## Model and mix at a glance

![Dot plot of mean accuracy over AfriMMLU, AfriXNLI, Belebele and SIB-200 per model, human vs balanced mix. AfriqueQwen3.5-4B-50Langs 68.1 / 68.7; AfriqueQwen3.5-4B 64.7 / 65.2; Qwen3.5-4B-Base 56.7 / 57.0; Gemma4-E4B-it 56.4 / 56.5; Qwen3.5-4B 55.4 / 56.2; Gemma4-E2B-it 47.1 / 48.8; Gemma4-E2B 47.3 / 48.7. Untuned Qwen3.5-4B-Base reference: 50.1.](chart.png)

*afirka-llm-eval runs afri-sft-full, 10 Dec 2026 · reference: qwen3.5-4b-base-chat (untuned, same chat prompt)*

Every SFT'd model except the two Gemma4-E2B variants beats the untuned Qwen3.5-4B-Base reference. Within each model, the human and balanced dots sit close together.

## Results by benchmark

Scores are on 14 African languages (afirka-llm-eval, `full-coverage-14`), 0–100, higher is better. Classification uses the full test sets. Generation uses the same 100 seeded items per language. Rows are sorted by the four-benchmark average.

| Model | Mix | AfriMMLU | AfriXNLI | Belebele | SIB-200 | INJONGO intent | FLORES x→en | FLORES en→x | AfriMGSM | INJONGO slots |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AfriqueQwen3.5-4B-50Langs | human | 48.8 | 71.8 | 66.8 | 85.0 | 84.0 | 52.0 | 41.8 | 35.3 | 61.1 |
| AfriqueQwen3.5-4B-50Langs | balanced | 49.6 | 71.0 | 69.2 | 85.0 | 81.7 | 52.2 | 41.5 | 40.3 | 56.3 |
| AfriqueQwen3.5-4B | human | 46.3 | 69.4 | 62.8 | 80.1 | 79.1 | 47.5\* | 35.7\* | 29.5† (13 lang.) | 61.0† |
| AfriqueQwen3.5-4B | balanced | 48.2 | 68.8 | 65.6 | 78.3 | 76.3 | 45.6\* | 25.7\* | 27.2† | 55.7† |
| Qwen3.5-4B-Base | human | 43.4 | 59.7 | 53.0 | 70.8 | 67.3 | 40.9\* | 19.0\* | 20.5† | 50.4† |
| Qwen3.5-4B-Base | balanced | 44.1 | 60.3 | 52.5 | 71.3 | 61.2 | 40.6\* | 17.2\* | 20.6† | 47.4† |
| Gemma4-E4B-it | human | 41.2 | 60.6 | 51.1 | 72.5 | running | running | running | running | running |
| Gemma4-E4B-it | balanced | 42.1 | 60.5 | 50.8 | 72.7 | running | running | running | running | running |
| Qwen3.5-4B | human | 43.6 | 58.7 | 51.0 | 68.3 | 66.7 | 40.4 | 19.4 | 21.2 | 53.5 |
| Qwen3.5-4B | balanced | 43.4 | 59.2 | 51.2 | 71.0 | 60.7 | 40.3 | 17.9 | 22.4 | 49.5 |
| Gemma4-E2B-it | human | 35.5 | 49.4 | 39.6 | 63.9 | 50.4 | 34.5 | 17.5 | 9.5 | 44.0 |
| Gemma4-E2B-it | balanced | 37.1 | 53.5 | 40.1 | 64.5 | 44.6 | 34.2 | 16.3 | 9.5 | 40.7 |
| Gemma4-E2B | human | 33.0 | 49.6 | 39.2 | 67.5 | 52.6 | 40.5 | 21.9 | 8.7 | 50.0 |
| Gemma4-E2B | balanced | 33.6 | 53.4 | 38.6 | 69.2 | 43.5 | 40.1 | 20.7 | 6.9 | 22.9 |
| *Qwen3.5-4B-Base, untuned (same chat prompt)* | *none* | *40.5* | *50.9* | *47.7* | *61.2* | *24.2* | *37.9* | *16.3* | *not run* | *not run* |

\* Provisional: scored before the stop-token fix and rescored by cutting each output at its first chat marker. The rescore reproduces the original numbers exactly when nothing is cut. † Scored before the fix and not rescored, so not reliable until the rerun.

Metrics: accuracy for classification, chrF++ for FLORES, exact match for AfriMGSM, slot F1 for INJONGO slots.

## What the results show

**Starting model matters far more than mix.** After SFT, the African continued-pretrained Qwens lead the field. AfriqueQwen3.5-4B-50Langs is ahead of AfriqueQwen3.5-4B on every benchmark: Belebele +3 to +4, SIB-200 +5 to +7, FLORES en→x +6. Both are 12–18 points ahead of plain Qwen3.5-4B on Belebele. Gemma4-E4B-it is level with the Qwen3.5-4B models on classification. Gemma4-E2B and E2B-it trail by 8–10 points on average, and score under 10% on AfriMGSM.

**Human vs balanced is a wash on the general benchmarks.** On AfriMMLU, AfriXNLI, Belebele and SIB-200, the two mixes differ by at most 1.7 points on average per model. That is close to single-seed noise (about ±1 point). The balanced mix is marginally ahead for 6 of 7 models.

**The human mix's INJONGO lead is a data-share effect.** INJONGO intent training data makes up 11.1% of the human mix and 5.0% of the balanced one (5.54M vs 2.50M tokens). The gap is therefore not evidence that human-annotated data is better.

**Base vs instruct start makes no difference after SFT.** Gemma4-E2B and E2B-it end within 0.2 points of each other on the four-benchmark average. Qwen3.5-4B-Base and Qwen3.5-4B end within 1.3 points.

**SFT helps where we can measure it.** For Qwen3.5-4B-Base vs the same model untuned with the same chat prompt, SFT gains:

- AfriMMLU +3, AfriXNLI +9, Belebele +5 and SIB-200 +10
- INJONGO intent +37 to +43, though that test is in-domain because INJONGO train data is in both mixes
- FLORES x→en about +3 and en→x about +1 to +3 (provisional)

The SFT effect for the other models waits on tonight's baselines.

## Caveats before quoting numbers

- **Stop-token bug (fixed).** Until 12:43 SAST on 9 Dec, the eval harness did not stop SFT'd Qwen-family models at `<|im_end|>`. Outputs ran on into fake extra turns and were scored whole. This affects generation for Qwen3.5-4B-Base and AfriqueQwen3.5-4B, both mixes. Classification (log-likelihood) is unaffected. The fix is in afirka-llm-eval but not committed yet.
- **Repetition loops on FLORES en→x.** Under greedy decoding, the model often repeats a phrase until it reaches the token limit (a 3-word phrase repeated 5 or more times). The rate is 30–53% for Gemma4-E2B, Gemma4-E2B-it and Qwen3.5-4B, about 1% for 50Langs, and 37% for the untuned Qwen base, so SFT did not cause it. The en→x scores are measured with these loops left in.
- **Gemma4-E2B balanced, INJONGO slots 22.9 vs 50.0 for human:** not yet explained. We need to check the predictions before reading anything into it.
- **Single seed:** about ±1 point of noise on classification. Generation uses 100 items per language.
- **Not comparable:** the 3 Dec zero-shot baselines (different harness, no chat template, few-shot prompts). Validation loss across mixes or tokenizers isn't comparable either.

## Next steps

1. Let the Gemma4-E4B-it evals finish, then the queued generation reruns and the four untuned baselines (about 01:00 SAST on 11 Dec).
2. Commit the harness fix and the new model configs in afirka-llm-eval.
3. Decide how to handle en→x repetition loops (leave as is, cap length, or add a repetition penalty) before treating en→x as final.
4. Publish the final table with SFT vs untuned deltas for every model, and close questions 1, 6 and 7.
