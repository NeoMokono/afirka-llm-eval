# Experiment workflow

How to answer "what improves after Afirka LLM training, on which tasks and languages, against which
baseline, and what is the evidence?" with this repo. Commands assume the repo root and an installed
environment (see the README). Nothing here has been run on your behalf except where stated.

## Phase 1: establish baselines

```bash
python -m eval.verify                                   # dataset facts still match the pinned revisions
python -m eval.runner --model gemma-4-e2b-it afirka-sft --languages zul xho eng --run-id baseline-1
python -m eval.inspect --benchmark afrimmlu --model afirka-sft --run baseline-1   # look at every benchmark
```

* Base and SFT get identical datasets, splits, languages, prompts, few-shot examples, seed,
  decoding and scoring. What may legitimately differ (chat template, system prompt, tokenizer) is
  recorded in `run.json` (`model.prompt_mode`, `chat_template_sha256`, `deviations`), and
  `eval.compare` prints `PROTOCOL DIFFERS` / `prompt mode` notes when benchmark protocols or prompt
  modes differ.
* Use `--limit 50` first: a seeded subset, the same for every model. Then the full run.
* Read `samples.md` for **every** benchmark before trusting a number. In a 30-example pilot, this
  is how an SFT model that emitted `LOC`/`ORG` labels and newline separators instead of the 23
  INJONGO slot types (slot-F1 0.00), and one that put only 64% of its probability on valid Belebele
  letters, were identified as *format* problems rather than knowledge problems.

## Phase 2: gains and regressions

```bash
python -m eval.compare --baseline gemma-4-e2b-it --candidate afirka-sft --run baseline-1 --by-language --out reports/baseline-1.md
```

* Δ = candidate − baseline, so a **positive Δ is an improvement** for every metric here (all are
  higher-is-better, 0-100). Δ% = Δ / baseline, shown as `n/a` when the baseline is 0.
* "Overall" is the mean over languages that are `ok` for **both** models: a language that failed for
  one cannot change the comparison unnoticed. There is deliberately no cross-benchmark aggregate.
  If you add one, document its weights and keep it optional.
* Per-language verdict (↑ ↓ ~) needs a Holm-adjusted p < 0.05 within the benchmark. Per-language
  CIs/p-values come from paired predictions (same example ids for both models): McNemar exact for
  right/wrong tasks, paired bootstrap otherwise.
* Before calling something a regression, check the things aggregates hide: `prediction_distribution`
  (answer-position bias), `mean_option_mass` (answer-format drift), parse-failure and truncation
  counts (MGSM, INJONGO), `share_pred_pairs_unknown_label` (slots), and per-class recall.
* Differences under ~1 point on choice tasks are within measured bf16 numerical noise
  (`docs/benchmarks.md`).

## Phase 3: language coverage

```bash
python -m eval.compare --coverage                                   # which languages each dataset ships
python -m eval.compare --coverage --model afirka-sft gemma-4-e2b-it # + what was actually run
```

Cells are the score (a real `0.0` stays `0.0`), `n/a` = the dataset does not ship the language,
`FAIL` = the run failed on it (reason in `metrics.json`), `--` = shipped but not run. The static
dataset-coverage table is in [`coverage.md`](coverage.md).

Not implemented, and not needed to make the first comparisons valid: language identification,
code-switching, dialectal variation and locally validated generation tasks. Adding one means a new
module in `src/eval/benchmarks/` (a `Benchmark` subclass), an entry in `configs/benchmarks.yaml`
with a verified source, and tests on a synthetic fixture.

## Phase 4: more models

Add an entry to `configs/models.yaml`; no code change. `configs/models.yaml` already lists
`nemotron-nano-9b-v2` as an external reference. Before reading anything into it:

* Its card lists English, German, Spanish, French, Italian, Japanese (and a few more); **no African
  language**. A low score on isiZulu says "unsupported language", not "weaker model". Use it for
  the `eng`/`fra` rows (retention, sanity) and compare African languages only against models that
  claim them.
* Integration status: it loads with `transformers`' native NemotronH class and ran through this
  adapter on a 12-example smoke test (AfriMMLU, AfriXNLI, SIB-200 in English and French, INJONGO
  intent in English) with reasoning off via `/no_think`. Generation-heavy benchmarks and full-size
  runs have not been tried, and without the optional `mamba_ssm` / `causal_conv1d` kernels it is
  slow. Run `--limit 20` and read the samples before a full run.
* Licence: NVIDIA Open Model License.

When a protocol difference is unavoidable, write it in the model's `deviations:` field; it is saved
with every run.

## Phase 5: statistics

What exists: paired bootstrap CIs of Δ (macro-averaged over languages for "overall"), exact McNemar
tests, Holm adjustment across languages within a benchmark.

What these do **not** cover: they describe sampling noise over a *fixed* test set. They do not
describe training-run variance. Evaluating one SFT checkpoint once, a Δ larger than its CI can
still be seed luck, and re-running inference on the same fixed examples is not independent
evidence (greedy decoding gives the same outputs). A defensible design:

1. Train ≥3 SFT runs per condition with different seeds (and, ideally, different data orders).
2. Add each as its own model in `models.yaml` (`afirka-sft-s1`, `-s2`, `-s3`) and evaluate all.
3. `python -m eval.compare --baseline base --candidate afirka-sft-s1 afirka-sft-s2 afirka-sft-s3`
   gives each seed's Δ; the spread across seeds is the training-run variance. Test the *mean* Δ
   across seeds (e.g. a bootstrap over seeds), not any single seed. This aggregation step is not
   automated here.

## Training metrics versus downstream evaluation

Loss and perplexity are not downstream evidence and nothing here reads them. Put them (or a link to
the W&B run) in a model's `training:` field in `models.yaml` so they are saved next to the results
as metadata; never use them to select or rank a checkpoint.

## Contamination

See the end of [`benchmarks.md`](benchmarks.md). Before a final claim, run the overlap screen
against the SFT training files and record the output with the results:

```bash
python -m eval.contamination --train-data ~/_models/afrigemma-sft-top40-gold/training-data/processed/train \
    --benchmarks sib200 flores200_en2x afrimmlu --languages zul xho --out results/contamination.json
```

An existing audit stored with that training set lists AfriMMLU, AfriXNLI, AfriMGSM and Belebele as
checked and `flores_plus` as unresolved; FLORES-200 and SIB-200 (built from FLORES sentences) are
the ones to look at first. Remember it is a screen, not an audit.
