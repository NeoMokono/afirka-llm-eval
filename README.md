# afirka-llm-eval

A small, reproducible evaluation harness for Afirka LLM checkpoints on African-language
benchmarks. It is built to answer one question: **what improves after SFT, on which tasks and
languages, against which baseline, and can I inspect the evidence behind every score?**

Plain Python, YAML configs, JSON/JSONL results. No database, dashboard or tracker.

## Benchmarks

| benchmark | measures | scored by | primary metric |
|---|---|---|---|
| `afrimmlu` | knowledge, multiple choice (5 subjects) | answer-letter log-likelihood | accuracy |
| `afrixnli` | natural language inference | label-word log-likelihood | accuracy (+ macro-F1) |
| `flores200_en2x`, `flores200_x2en` | machine translation | greedy generation | chrF++ (+ BLEU, spBLEU) |
| `afrimgsm` | grade-school maths | 8-shot generation, final number | exact match |
| `belebele` | reading comprehension | answer-letter log-likelihood | accuracy |
| `injongo_intent`, `injongo_slots` | intent detection; slot filling | generation | accuracy; span-F1 |
| `sib200` | topic classification | category log-likelihood | accuracy (+ macro-F1) |

Every dataset id, pinned revision, licence, language list and split size is in
[`configs/benchmarks.yaml`](configs/benchmarks.yaml) and was verified against the Hub
(`python -m eval.verify`). Prompts, scoring, deviations from each official procedure and dataset
problems found are in [`docs/benchmarks.md`](docs/benchmarks.md). Language coverage:
[`docs/coverage.md`](docs/coverage.md). Experiment workflow (baselines, gains/regressions,
statistics, extra models): [`docs/experiments.md`](docs/experiments.md).

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[hf,dev]"        # drop `hf` if you only want to inspect/compare results
export HF_TOKEN=...               # FLORES-200 is gated: accept the terms at huggingface.co/datasets/facebook/flores
pytest                            # 99 tests; no GPU, no model or dataset downloads
```

Hardware and cost (measured, Gemma-4-E2B in bf16, batch 16, one A100 40 GB, about 11-12 GB used; a
9B model needs about 18 GB for weights alone; CPU is impractical). Wall time for **one language**
(isiZulu, full test sets), all nine benchmarks: **32 min for the base model, 67 min for the SFT
LoRA** (it generates longer outputs). The long parts are FLORES en→x (18 / 38 min) and AfriMGSM
(9 / 14 min); every choice benchmark takes 4-30 s. The full suite over every language is therefore
well over a day per model: use `--languages` and `--limit` for iteration.

## Configure a model

Models live in [`configs/models.yaml`](configs/models.yaml); no source change is needed.

```yaml
models:
  gemma-4-e2b-it:                      # baseline
    model: google/gemma-4-E2B-it
    # no `revision`: hub models load at the sha in configs/models.lock.yaml
  afirka-sft:                          # LoRA checkpoint on that base
    model: google/gemma-4-E2B-it
    adapter: ~/_models/afrigemma-sft-top40-gold/checkpoints/epoch_3_step_6499/model
```

`afirka-sft` points at the LoRA checkpoint found on this machine; check it is the one you mean.
Also supported: local full checkpoints (`model: /path`), `merge_adapter`, `chat`, `system_prompt`,
`dtype`, `batch_size`, and a free-text `deviations:` field for any protocol difference between models.

## Run

```bash
# one benchmark, two languages, a quick seeded subset
python -m eval.runner --model gemma-4-e2b-it --benchmarks afrimmlu --languages zul xho --limit 50

# the full suite for base and SFT under one run id (all languages each benchmark ships: this is long)
python -m eval.runner --model gemma-4-e2b-it afirka-sft --run-id baseline-1
python -m eval.runner --model afirka-sft --run-id baseline-1 --resume      # continue after an interruption
```

Useful flags: `--languages zul xho eng` or `--language-set full-coverage-14` (the 14 languages every
benchmark ships; sets live in `configs/language_sets.yaml`), `--shots 0` or `--shots afrimgsm=4`, `--seed`,
`--no-predictions`, `--data-root DIR` (offline dataset mirror). A failed language is recorded and
the run continues; the exit code is non-zero if any unit failed. A run id is never overwritten
without `--resume`.

## Inspect the evidence behind a score

```bash
python -m eval.inspect --benchmark afrimmlu --model afirka-sft                      # 3-5 examples (samples.md)
python -m eval.inspect --benchmark afrimmlu --model afirka-sft --language xho --wrong --n 3
python -m eval.inspect --benchmark flores200_en2x --model afirka-sft --language zul --id zul-en2x-0007
```

Each example shows the benchmark and version, id and language, template and scoring method, the
inputs, the reference, the exact rendered prompt sent to the model, the raw output, the prediction
extracted for scoring, whether it is correct, a plain-English scoring explanation, and any warnings.
Full per-example records are in `predictions/<language>.jsonl`.

## Compare models

```bash
python -m eval.compare --baseline gemma-4-e2b-it --candidate afirka-sft --run baseline-1 --by-language
python -m eval.compare --coverage --model gemma-4-e2b-it afirka-sft        # score / n/a / FAIL / -- per language
```

`--run` picks the run id (default: the latest run holding each model; `RUN/MODEL` works too). Prints
baseline, candidate, absolute change and relative change. Positive change = candidate
better, for every metric. Overall is the mean over languages that are ok for both models.
Per-language CIs and Holm-adjusted p-values are paired over examples. There is no cross-benchmark
aggregate. It flags protocol and prompt-mode differences. Runs from the `mock` model are
synthetic and refused unless `--allow-synthetic`.

## Where results go

`results/<run_id>/<model_id>/` (git-ignored):

```
run.json                              status, git commit, model revision/adapter hash, libraries, command
<benchmark>/metrics.json              overall + per-language + per-category scores, n, protocol, status
<benchmark>/predictions/<lang>.jsonl  every example (optional)
<benchmark>/samples.md                the 3-5 readable examples
```

Language status is `ok`, `unsupported` (dataset lacks it), or `failed` (with the error); a missing
entry means not run, and a real `0.0` stays `0.0`. A run is `running` / `complete` / `partial` /
`failed` / `interrupted`; a `running` run with an old heartbeat crashed.

## The per-item table

```bash
python -m eval.table build        # results/*/*/*/predictions/*.jsonl -> results/items.parquet
python -m eval.table info
python -m eval.table check        # re-derive every stored score from the table alone
```

One row per (run, model, task, language, item). The first ten columns are `model, checkpoint,
seed, task, language, item_id, prompt_hash, prediction, gold, logprob`; the rest (score, per-choice
log-probs, scoring detail, rendered prompt, raw output) make every score re-derivable and the item
viewer self-contained. `seed` is the evaluation seed, `logprob` is log P(prediction) and exists for
log-likelihood tasks only, and `checkpoint` is the base revision plus the adapter SHA-256. Column
definitions are in the docstring of [`src/eval/table.py`](src/eval/table.py). The runner's JSONL stays the
source of truth; rebuild the table after a run.

## Reproducibility

Datasets are pinned by commit SHA; each result stores the revision, template id, shots, seed,
split, decoding and a hash of the whole protocol. `run.json` stores the model revision, the SHA-256
of the adapter (verified tensor-by-tensor after loading), prompt mode and chat-template hash,
dtype and batch size, library versions, GPU, sacrebleu signatures and the repo's git commit/dirty
flag (recorded once the repo has a commit). Decoding is greedy; few-shot examples and `--limit`
subsets are seeded and identical across models. bf16 batching adds about ±1 point of numerical
noise to choice scores (measured; see `docs/benchmarks.md`): compare models run with the same dtype
and batch size, which is the default.

## Known limitations

* No contamination audit has been done. `python -m eval.contamination` screens training files for
  verbatim n-gram reuse; "0 flagged" is not proof of a clean benchmark. FLORES-200, Belebele and
  SIB-200 share source text; INJONGO's Hub `eng` train split contains its entire `eng` test set.
* Prompts are ours, not the official ones, and one prompt per task (the papers average several);
  absolute numbers are not directly comparable with published ones. See `docs/benchmarks.md`.
* FLORES-200 here is the original `facebook/flores` release, not FLORES+. Belebele is zero-shot only.
* Sampling-noise statistics only: no training-seed variance, no multi-seed aggregation helper.
* Not implemented: language ID, code-switching, dialect and locally validated generation tasks;
  LLM-as-judge (none is used, so no judge-model fields are recorded).
* `nemotron-nano-9b-v2` is configured and smoke-tested only (12 examples, English/French, four
  benchmarks); it supports no African language, so use it as an English/French reference.
