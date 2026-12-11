# Evaluating the NeMo K-series checkpoints on another machine

These are the Gemma-4-E2B-it LoRAs trained with NeMo AutoModel (K6/K10/K14 mixtures, the two-epoch
P2/P3/P4 runs, nested K10 P2 50M, and AfriGemma Top-40 Gold). They are the `kseries-*` entries in
[`configs/models.yaml`](../configs/models.yaml). The checkpoints live on the machine they were
trained on, so the evaluation runs there and only the results come back.

The protocol is identical to the `gemma-4-e2b-it` baseline already scored in run ids
`afri-sft-full` and `afri-sft-gen100`. That baseline is not rerun on the other machine: the K-series
results are copied back next to it and compared there.

| run id | benchmarks | languages | examples |
|---|---|---|---|
| `afri-sft-full` | afrimmlu afrixnli belebele sib200 injongo_intent | full-coverage-14 | all |
| `afri-sft-gen100` | flores200_en2x flores200_x2en afrimgsm injongo_slots | full-coverage-14 | `--limit 100` per language (seeded) |

Measured on one A100 40 GB for an E2B adapter: about 20 minutes for `afri-sft-full` and about 2.5 hours
for `afri-sft-gen100`, most of it FLORES en→x. Twelve models take about 1.5 days on one GPU, or about
18 hours split over two.

## 1. Code and environment

Needs a GPU with at least 16 GB free, Python 3.11 or later (3.13 tested), and about 15 GB of disk
for the base model.

```bash
git clone https://github.com/NeoMokono/afirka-llm-eval.git && cd afirka-llm-eval
git checkout eval-14-languages            # must include "Stop generation at chat turn-end tokens"
python3 -m venv .venv && source .venv/bin/activate
sed -n 's/^- //p' ENV.lock | grep -v '^afirka-llm-eval' > /tmp/afirka-constraints.txt
pip install -c /tmp/afirka-constraints.txt -e ".[hf,dev]"
# If torch fails to resolve, install the torch build that matches the driver first, then rerun the line above.
pytest -q                                  # no GPU or downloads needed
```

Set the Hugging Face token. FLORES-200 is gated, so accept its terms first at
huggingface.co/datasets/facebook/flores.

```bash
export HF_TOKEN=...                        # do not commit it or write it into the repo
export HF_HOME=/path/with/space/hf-cache   # optional
```

The base model loads at the commit pinned in `configs/models.lock.yaml`. If Casper's runs
recorded a different `google/gemma-4-E2B-it` revision, note it in the report; do not edit the lock.

## 2. Link the checkpoints

Find each run's final NeMo step directory, `.../epoch_E_step_S/`, which contains `model/adapter_model.safetensors`.
Link it under one directory, using the model id as the link name:

```bash
export KSERIES_CKPTS=$HOME/kseries-ckpts
mkdir -p "$KSERIES_CKPTS"
ln -sfn /home/casper/checkpoints/gemma4-e2b-k14/p3-r32-1k-v1/epoch_0_step_999 "$KSERIES_CKPTS/kseries-k14-p3-r32-1k"
# ...one line per checkpoint that exists, then check them all:
ls -l "$KSERIES_CKPTS"/*/model/adapter_model.safetensors
sha256sum "$KSERIES_CKPTS/kseries-k14-p3-r32-1k/model/adapter_model.safetensors"
#   expected da196a1ef094f1708f6a8d2254ac12b0449f9c969e5d3c74ba74320df5fe085f
```

| model id | run | step directory |
|---|---|---|
| `kseries-k6-r32-1k` | K6, rank 32, 1,000 updates | `epoch_0_step_999` |
| `kseries-k10-r32-1k` | K10, rank 32, 1,000 updates | `epoch_0_step_999` |
| `kseries-k14-p3-r32-1k` | K14 P3, rank 32, 1,000 updates (`gemma4-e2b-k14/p3-r32-1k-v1`) | `epoch_0_step_999` |
| `kseries-k6-p2-r16-2ep` | K6 P2, rank 16, NVIDIA LR, 2 epochs | step 2115 |
| `kseries-k10-p2-r32-2ep` | K10 P2, rank 32, original LR, 2 epochs | step 2115 |
| `kseries-k10-p2-r16-2ep` | K10 P2, rank 16, NVIDIA LR, 2 epochs | step 2115 |
| `kseries-k14-p3-r16-2ep` | K14 P3, rank 16, NVIDIA LR, 2 epochs | step 2109 |
| `kseries-k10-p4-r16` | K10 P4, rank 16, 100M tokens | step 3361 |
| `kseries-k14-p4-r16` | K14 P4, rank 16, 140M tokens | step 4707 |
| `kseries-k10-p2-nested50m-r16` | nested K10 P2 50M (`p2-nested-50m-r16-2ep-nvidia-lr-v1`) | step 3373, if it finished |
| `kseries-top40-gold-s6499` | AfriGemma Top-40 Gold, latest archived | `epoch_3_step_6499` |
| `kseries-top40-gold-s5999` | AfriGemma Top-40 Gold, lowest validation loss | `epoch_2_step_5999` |

Step numbers are NeMo's zero-based update index. If a run's last directory is not the step listed,
link the last one and say so in the report. Leave out any checkpoint that is missing: the queue
script skips models that are not linked.

## 3. Smoke test (about 2 minutes)

```bash
python -m eval.runner --model kseries-k14-p3-r32-1k --benchmarks sib200 flores200_x2en \
  --languages zul --limit 8 --run-id smoke-kseries
python -m eval.inspect --run smoke-kseries --benchmark flores200_x2en --model kseries-k14-p3-r32-1k
```

In `results/smoke-kseries/*/run.json`, `model.adapter.n_tensors_verified` must be greater than 0
(552 for a rank-16 E2B adapter). Translations must stop after one sentence, with no `model`/`assistant` run-on.
Then delete the smoke run: `rm -r results/smoke-kseries`.

## 4. Run the queue

```bash
mkdir -p logs
setsid nohup scripts/run_kseries.sh > logs/kseries-queue.log 2>&1 &
# one GPU per queue: split the models over two GPUs
CUDA_VISIBLE_DEVICES=0 setsid nohup scripts/run_kseries.sh kseries-k14-p3-r32-1k kseries-k6-r32-1k ... > logs/q0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 setsid nohup scripts/run_kseries.sh kseries-k10-p4-r16 ... > logs/q1.log 2>&1 &
tail -f logs/kseries-queue.log
```

The script is safe to rerun after a crash or a reboot, because every call uses `--resume`. Do not run
the same model in two queues at once.

## 5. Contamination screen (if the training data is on that machine)

The K6 P2 mixture is known to contain FLORES devtest sentences and text matching Belebele and
SIB-200 items. Screen each mixture that is available. It runs on CPU:

```bash
python -m eval.contamination --train-data /path/to/<mixture>/train \
  --benchmarks flores200_en2x flores200_x2en belebele sib200 afrimmlu afrixnli \
  --languages amh hau ibo kin lin lug orm sna sot swa wol xho yor zul \
  --out results/contamination-<mixture>.json
```

## 6. Bring the results back

```bash
tar czf kseries-results.tgz results/afri-sft-full/kseries-* results/afri-sft-gen100/kseries-* \
  results/contamination-*.json logs/
```

Copy the archive to the main eval machine, unpack it in `~/afirka-llm-eval`, and compare:

```bash
python -m eval.compare --baseline gemma-4-e2b-it --candidate kseries-k14-p3-r32-1k --run afri-sft-full --by-language
python -m eval.compare --baseline gemma-4-e2b-it --candidate kseries-k14-p3-r32-1k --run afri-sft-gen100 --by-language
python -m eval.table build && python -m eval.table check
```

Report the hostname and GPU, the commit from `run.json` (`git.commit`, which should be clean), each
adapter's SHA-256 (also in `run.json`), any checkpoint missing or replaced, and any failed units.
