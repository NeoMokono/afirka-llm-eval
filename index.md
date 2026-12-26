---
title: Afirka-SFT status update, 10 Dec 2026
---

# Afirka-SFT status update, 10 Dec 2026

Started 10 December 2026 · final SFT results 11 December 2026 · all untuned baselines complete, 26 December 2026, 17:15 SAST

## Summary

All runs are finished: 14 SFT adapters (7 models × 2 mixes) and 11 untuned baselines, all evaluated on the same harness. The last job ended at 18:18 SAST on 14 Dec. Every generation score is now clean, because the runs affected by the stop-token bug were rerun on the fixed harness.

- **Best model:** AfriqueQwen3.5-4B-50Langs + SFT is the best SFT model on every benchmark. It averages 68 on the four general benchmarks, against 56–57 for Qwen3.5-4B and Gemma4-E4B-it. The untuned AfriqueQwen3.5-4B-Instruct-v2 still beats it on AfriMGSM (41.6 vs 35.3 / 40.3).
- **What SFT adds**, measured against each model's own untuned start: 2.5–6 points on the four-benchmark average for instruct models, and 5–21 points for base models (5 for Qwen3.5-4B-Base, 9 for AfriqueQwen3.5-4B, 18–19 for Gemma4-E2B, 20–21 for 50Langs). INJONGO intent gains 15–43 points, but that test is in-domain. Maths drops 4–9 points against the instruct models only, and is unchanged against the base models.
- **Gemma translation regresses:** after SFT, Gemma FLORES en→x drops 3.5–7 points, and the share of outputs stuck in repetition loops roughly doubles.
- **Human vs balanced mix:** no meaningful difference. The human mix's INJONGO lead comes from it holding twice the INJONGO training data.

## Questions the experiments answer

All seven questions are answered. Averages are over AfriMMLU, AfriXNLI, Belebele and SIB-200, given as human mix / balanced mix.

| # | Question | Comparison | Status | Answer |
| --- | --- | --- | --- | --- |
| 1 | Does training only on human-annotated data beat a balanced mix of the same size? | human_50m vs balanced_50m, 50M tokens each, on all 7 models | Answered | No. Classification differs by at most 1.7 points, within single-seed noise. FLORES x→en is within 0.4 points. The human mix is 0.3–1.9 points higher on FLORES en→x in all 7 models, and AfriMGSM has no consistent winner. The human mix's INJONGO lead comes from it holding twice the INJONGO training data (11.1% vs 5.0%). |
| 2 | Which starting model gives the best African SFT model? | 7 models, one SFT recipe | Answered | AfriqueQwen3.5-4B-50Langs: the best SFT model on every benchmark, with a 68.1 / 68.7 average. |
| 3 | Does African continued pretraining still help after SFT? | AfriqueQwen3.5-4B and AfriqueQwen3.5-4B-50Langs vs Qwen3.5-4B-Base | Answered | Yes, by a wide margin. The average is 8–12 points higher, Belebele 10–17, FLORES en→x 19–21 and AfriMGSM 11–14 (AfriqueQwen3.5-4B vs Qwen3.5-4B-Base). |
| 4 | Does covering more languages in continued pretraining help? | AfriqueQwen3.5-4B-50Langs vs AfriqueQwen3.5-4B | Answered | Yes. The average is 3.5 points higher, FLORES en→x 3–4 points and FLORES x→en 2 points, and 50Langs is ahead on every benchmark. |
| 5 | Should SFT start from the base or the instruct checkpoint? | Gemma4-E2B vs Gemma4-E2B-it; Qwen3.5-4B-Base vs Qwen3.5-4B | Answered | For classification it makes no difference: the pairs end within 0.2 points (Gemma) and 1.3 points (Qwen) of each other. For Gemma4-E2B translation, start from the base: it is 6 points higher on FLORES x→en and 4 points higher on en→x. Qwen is equal on generation. |
| 6 | How much does model size matter within Gemma 4? | Gemma4-E4B-it vs Gemma4-E2B-it | Answered | A lot. E4B-it is 8–9 points higher on classification, 9–11 on AfriMGSM, 6 on FLORES x→en and 4–5 on en→x. |
| 7 | How much does SFT add over the untuned model? | Each SFT'd model vs the same model untuned, same harness. Instruct models prompted with the chat format, base models with plain text | Answered | Classification improves in every model, by 2.5–6 points for instruct models and 5–21 for base models. Translation improves strongly for base models (FLORES x→en +10 to +26) and falls for Gemma instruct models. AfriMGSM falls 4–9 points against instruct models but is unchanged against base models (−2 to +3). Details in the next section. |

## What SFT changes

Change from the untuned model to the SFT'd one, in points, human mix / balanced mix. Instruct models are compared with their chat-prompt untuned run, and base models with their plain-prompt untuned run (see the next section). The loop rate is the share of FLORES en→x outputs that repeat a 3-word phrase 5 or more times.

| Model | 4-benchmark average | INJONGO intent | INJONGO slots | AfriMGSM | FLORES x→en | FLORES en→x | en→x loop rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Instruct models* | | | | | | | |
| Gemma4-E2B-it | +2.5 / +4.2 | +20.6 / +14.8 | +13.2 / +9.9 | −5.2 / −5.2 | −1.1 / −1.4 | −5.5 / −6.7 | 21% → 47% / 53% |
| Gemma4-E4B-it | +4.4 / +4.5 | +25.0 / +20.6 | +16.3 / +10.2 | −6.8 / −8.6 | +0.4 / +0.2 | −3.5 / −5.4 | 20% → 31% / 38% |
| Qwen3.5-4B | +5.1 / +5.9 | +31.7 / +25.7 | +23.7 / +19.7 | −4.9 / −3.7 | +2.1 / +2.0 | +0.7 / −0.8 | 33% → 33% / 39% |
| *Base models* | | | | | | | |
| Qwen3.5-4B-Base | +4.9 / +5.3 | +37.2 / +31.1 | +17.5 / +14.5 | −0.1 / +1.9 | +14.0 / +13.7 | +5.2 / +3.4 | 33% → 34% / 42% |
| AfriqueQwen3.5-4B | +8.9 / +9.5 | +37.5 / +34.7 | +29.2 / +23.8 | +3.2 / +2.4 | +26.2 / +26.4 | +17.8 / +17.2 | 72% → 6% / 9% |
| Gemma4-E2B | +18.0 / +19.4 | +23.2 / +14.1 | +33.4 / +6.2 | +3.2 / +1.4 | +10.2 / +9.8 | +5.9 / +4.7 | 36% → 30% / 35% |
| AfriqueQwen3.5-4B-50Langs | +20.2 / +20.8 | +22.5 / +20.3 | +27.1 / +22.4 | −1.7 / +3.3 | +25.5 / +25.7 | +20.0 / +19.8 | 68% → 1% / 1% |

The maths drop appears only against the instruct models. They had their own maths post-training, and our mixes hold very little maths to replace it: about 3,000–4,000 tokens per priority language in the human mix. The base models had no such training to lose. The Gemma translation drop and the rise in loops also appear only in the instruct models.

The untuned AfriqueQwen3.5-4B base is the same checkpoint we trained from. A second reference is the AfriqueQwen team's own instruct model, AfriqueQwen3.5-4B-Instruct-v2. Our SFT beats it on classification (64.7 / 65.2 vs 60.1 average) and INJONGO slots (61.0 / 55.7 vs 31.1). It ties on FLORES en→x and loses on AfriMGSM (34.9 / 34.1 vs 41.6).

## How untuned base models are prompted

A base model has only seen plain text. SFT teaches it a chat format, with markers for where the user's turn ends and the model's reply starts. We first ran the untuned base models with those markers, so that the prompt matched the SFT'd model exactly. They did not follow it, so those scores mostly measure unfamiliarity with the format.

Chat prompt (what the SFT'd model sees, shown for Gemma on a Swahili AfriMMLU question):

```
<bos><|turn>user
The following are multiple choice questions (with answers) about elementary mathematics. Respond with only the letter (A, B, C or D) of the correct option.

Thamana ya p ni nini katika 24 = 2p?
A. p = 4
B. p = 8
C. p = 12
D. p = 24
Answer:<turn|>
<|turn>model
```

Plain prompt (the same question, no markers):

```
The following are multiple choice questions (with answers) about elementary mathematics. Respond with only the letter (A, B, C or D) of the correct option.

Thamana ya p ni nini katika 24 = 2p?
A. p = 4
B. p = 8
C. p = 12
D. p = 24
Answer:
```

On this question, untuned Gemma4-E2B puts 5% of its probability on A–D with the chat prompt and 67% with the plain one. The SFT'd model puts over 99% on them.

Average of the four classification benchmarks for the untuned base models under each prompt:

| Model | Untuned, chat prompt | Untuned, plain prompt | SFT, human / balanced |
| --- | ---: | ---: | ---: |
| Gemma4-E2B | 23.0 | 29.3 | 47.3 / 48.7 |
| Qwen3.5-4B-Base | 50.1 | 51.8 | 56.7 / 57.0 |
| AfriqueQwen3.5-4B | 42.1 | 55.7 | 64.7 / 65.2 |
| AfriqueQwen3.5-4B-50Langs | 47.3 | 47.9 | 68.1 / 68.7 |

The SFT gains in this page for base models are measured against the plain-prompt column. Plain prompts are still zero-shot: no worked examples are given, so base models score low on generation, and untuned Gemma4-E2B answers "neutral" to every AfriXNLI question.

## Model and mix at a glance

![Dot plot of mean accuracy over AfriMMLU, AfriXNLI, Belebele and SIB-200 per model, human vs balanced mix. AfriqueQwen3.5-4B-50Langs 68.1 / 68.7; AfriqueQwen3.5-4B 64.7 / 65.2; Qwen3.5-4B-Base 56.7 / 57.0; Gemma4-E4B-it 56.4 / 56.5; Qwen3.5-4B 55.4 / 56.2; Gemma4-E2B-it 47.1 / 48.8; Gemma4-E2B 47.3 / 48.7. Untuned Qwen3.5-4B-Base reference: 50.1.](chart.png)

*afirka-llm-eval runs afri-sft-full, 10 Dec 2026 · reference: qwen3.5-4b-base-chat (untuned, same chat prompt)*

Every SFT'd model except the two Gemma4-E2B variants beats the untuned Qwen3.5-4B-Base reference. Within each model, the human and balanced dots sit close together. The other untuned baselines are in the table below.

## Results by benchmark

Scores are on 14 African languages (afirka-llm-eval, `full-coverage-14`), 0–100, higher is better. Classification uses the full test sets. Generation uses the same 100 seeded items per language. SFT rows are sorted by the four-benchmark average, and the untuned baselines (in italics) follow. The chat-prompt rows for base models are kept for reference but are not fair baselines.

| Model | Mix | AfriMMLU | AfriXNLI | Belebele | SIB-200 | INJONGO intent | FLORES x→en | FLORES en→x | AfriMGSM | INJONGO slots |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AfriqueQwen3.5-4B-50Langs | human | 48.8 | 71.8 | 66.8 | 85.0 | 84.0 | 52.0 | 41.8 | 35.3 | 61.1 |
| AfriqueQwen3.5-4B-50Langs | balanced | 49.6 | 71.0 | 69.2 | 85.0 | 81.7 | 52.2 | 41.5 | 40.3 | 56.3 |
| AfriqueQwen3.5-4B | human | 46.3 | 69.4 | 62.8 | 80.1 | 79.1 | 49.7 | 38.4 | 34.9 | 61.0 |
| AfriqueQwen3.5-4B | balanced | 48.2 | 68.8 | 65.6 | 78.3 | 76.3 | 49.9 | 37.7 | 34.1 | 55.7 |
| Qwen3.5-4B-Base | human | 43.4 | 59.7 | 53.0 | 70.8 | 67.3 | 40.9 | 19.0 | 20.6 | 50.4 |
| Qwen3.5-4B-Base | balanced | 44.1 | 60.3 | 52.5 | 71.3 | 61.2 | 40.6 | 17.2 | 22.6 | 47.4 |
| Gemma4-E4B-it | human | 41.2 | 60.6 | 51.1 | 72.5 | 63.8 | 40.3 | 22.5 | 20.6 | 54.3 |
| Gemma4-E4B-it | balanced | 42.1 | 60.5 | 50.8 | 72.7 | 59.4 | 40.1 | 20.6 | 18.8 | 48.2 |
| Qwen3.5-4B | human | 43.6 | 58.7 | 51.0 | 68.3 | 66.7 | 40.4 | 19.4 | 21.2 | 53.5 |
| Qwen3.5-4B | balanced | 43.4 | 59.2 | 51.2 | 71.0 | 60.7 | 40.3 | 17.9 | 22.4 | 49.5 |
| Gemma4-E2B-it | human | 35.5 | 49.4 | 39.6 | 63.9 | 50.4 | 34.5 | 17.5 | 9.5 | 44.0 |
| Gemma4-E2B-it | balanced | 37.1 | 53.5 | 40.1 | 64.5 | 44.6 | 34.2 | 16.3 | 9.5 | 40.7 |
| Gemma4-E2B | human | 33.0 | 49.6 | 39.2 | 67.5 | 52.6 | 40.5 | 21.9 | 8.7 | 50.0 |
| Gemma4-E2B | balanced | 33.6 | 53.4 | 38.6 | 69.2 | 43.5 | 40.1 | 20.7 | 6.9 | 22.9 |
| *AfriqueQwen3.5-4B-50Langs, untuned, plain prompt* | *none* | *45.3* | *42.3* | *52.0* | *52.1* | *61.4* | *26.5* | *21.8* | *37.0* | *33.9* |
| *AfriqueQwen3.5-4B, untuned, plain prompt* | *none* | *45.0* | *50.8* | *56.4* | *70.6* | *41.6* | *23.4* | *20.6* | *31.6* | *31.8* |
| *Qwen3.5-4B-Base, untuned, plain prompt* | *none* | *44.6* | *51.7* | *47.5* | *63.4* | *30.1* | *26.9* | *13.8* | *20.7* | *32.9* |
| *Gemma4-E2B, untuned, plain prompt* | *none* | *31.1* | *33.4* | *27.7* | *25.0* | *29.3* | *30.3* | *16.0* | *5.5* | *16.6* |
| *AfriqueQwen3.5-4B-Instruct-v2, untuned* | *none* | *47.7* | *57.3* | *60.5* | *74.9* | *64.6* | *46.9* | *38.1* | *41.6* | *31.1* |
| *Gemma4-E4B-it, untuned* | *none* | *41.3* | *51.8* | *47.2* | *67.6* | *38.8* | *39.9* | *26.0* | *27.4* | *38.0* |
| *Qwen3.5-4B, untuned* | *none* | *42.2* | *44.5* | *47.2* | *67.3* | *35.0* | *38.3* | *18.7* | *26.1* | *29.8* |
| *Qwen3.5-4B-Base, untuned, chat prompt* | *none* | *40.5* | *50.9* | *47.7* | *61.2* | *24.2* | *37.9* | *16.3* | *not run* | *not run* |
| *Gemma4-E2B-it, untuned* | *none* | *34.7* | *47.7* | *37.7* | *58.3* | *29.8* | *35.6* | *23.0* | *14.7* | *30.8* |
| *AfriqueQwen3.5-4B-50Langs, untuned, chat prompt* | *none* | *37.7* | *49.7* | *51.6* | *50.3* | *38.7* | *19.9* | *21.4* | *27.9* | *5.0* |
| *AfriqueQwen3.5-4B, untuned, chat prompt* | *none* | *38.1* | *37.7* | *46.6* | *46.1* | *1.1* | *18.5* | *19.3* | *25.3* | *0.2* |
| *Gemma4-E2B, untuned, chat prompt* | *none* | *20.6* | *33.4* | *22.9* | *15.0* | *0.0* | *10.8* | *6.6* | *0.0* | *0.0* |

Metrics: accuracy for classification, chrF++ for FLORES, exact match for AfriMGSM, slot F1 for INJONGO slots.

## Run log

All times are SAST.

| Step | When |
| --- | --- |
| 14 adapters trained (7 models × 2 mixes) | 00:47 on 9 Dec to 12:10 on 10 Dec |
| Adapter evals (classification and generation) | finished 15:48 on 10 Dec |
| Generation reruns on the fixed harness (Qwen3.5-4B-Base, AfriqueQwen3.5-4B) | 15:48 to 19:52 on 10 Dec |
| Four untuned instruct-model baselines | 19:52 on 10 Dec to 00:08 on 11 Dec |
| Untuned base models with chat prompts (Gemma4-E2B, AfriqueQwen3.5-4B, 50Langs) | 20:59 on 13 Dec to 03:11 on 14 Dec |
| Untuned base models with plain prompts (those three and Qwen3.5-4B-Base) | 12:11 to 18:18 on 14 Dec |

## Caveats

- **Stop-token bug, fixed and rerun.** Until 12:43 SAST on 9 Dec, the eval harness did not stop SFT'd Qwen-family models at `<|im_end|>`. All affected generation runs were rerun on the fixed harness. For Qwen3.5-4B-Base, the reruns matched the earlier rescored numbers exactly. The fix is committed in afirka-llm-eval (`4be91b5`).
- **Repetition loops on FLORES en→x.** Under greedy decoding, the models often repeat a phrase until they reach the token limit, and the scores include these loops. SFT raises the loop rate for the Gemma instruct models but not for Qwen. The untuned AfriqueQwen base models loop on about 70% of outputs under plain prompts, and SFT cuts that to 1–9%.
- **AfriqueQwen3.5-4B-Instruct-v2 is a reference, not a baseline.** It is the AfriqueQwen team's own instruct model (on the Hub, the v2 id redirects to v1), not our starting checkpoint.
- **Gemma4-E2B balanced, INJONGO slots 22.9 vs 50.0 for human.** This is not a format failure: both adapters answer in the slot format. The balanced adapter more often predicts the wrong slot type, for example HOTEL_NAME for a time. The cause is not yet traced.
- **Untuned base models are zero-shot.** They get no worked examples, so their scores are low, and part of the SFT gain for base models is the model learning to follow instructions at all.
- **Single seed:** about ±1 point of noise on classification. Generation uses 100 items per language.
- **Not comparable:** the 3 Dec zero-shot baselines (different harness, no chat template, few-shot prompts). Validation loss across mixes or tokenizers isn't comparable either.

## Next steps

1. Fix the maths regression against the instruct models: raise the maths share of the mix and check AfriMGSM again.
2. Look into the Gemma instruct-model en→x loops: test a repetition penalty at eval time, and check the training targets for repeated text.
3. Trace the Gemma4-E2B balanced slot-type errors.
