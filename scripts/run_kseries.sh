#!/usr/bin/env bash
# Evaluate the NeMo K-series LoRAs (kseries-* in configs/models.yaml) under the same protocol as the
# gemma-4-e2b-it baseline in run ids afri-sft-full and afri-sft-gen100. Setup: docs/kseries-eval.md.
#
#   KSERIES_CKPTS=~/kseries-ckpts scripts/run_kseries.sh                       # every linked kseries-* model
#   KSERIES_CKPTS=~/kseries-ckpts scripts/run_kseries.sh kseries-k14-p3-r32-1k  # just these
#   SUITES=full scripts/run_kseries.sh ...                                      # full | gen | "full gen"
#
# Safe to rerun: every call uses --resume, so finished languages are skipped. A model whose
# $KSERIES_CKPTS/<id>/model/adapter_model.safetensors is missing is skipped with a warning.
set -uo pipefail
cd "$(dirname "$0")/.."

: "${KSERIES_CKPTS:?set KSERIES_CKPTS to the directory of kseries-* symlinks (docs/kseries-eval.md)}"
export KSERIES_CKPTS
PY=${EVAL_PY:-.venv/bin/python}
SUITES=${SUITES:-"full gen"}
LANGSET=full-coverage-14
mkdir -p logs

if [[ -z "${HF_TOKEN:-}" && "$SUITES" == *gen* ]]; then
  echo "HF_TOKEN is not set: FLORES-200 is gated and the gen suite will fail on it" >&2
  exit 2
fi

if (($#)); then
  models=("$@")
else
  mapfile -t models < <("$PY" -c "
import yaml
for k in yaml.safe_load(open('configs/models.yaml'))['models']:
    if k.startswith('kseries-'): print(k)")
fi

failed=()
for m in "${models[@]}"; do
  if [[ ! -s "$KSERIES_CKPTS/$m/model/adapter_model.safetensors" ]]; then
    echo "SKIP $m: no $KSERIES_CKPTS/$m/model/adapter_model.safetensors" >&2
    continue
  fi
  for suite in $SUITES; do
    case $suite in
      full) args=(--benchmarks afrimmlu afrixnli belebele sib200 injongo_intent --run-id afri-sft-full) ;;
      gen)  args=(--benchmarks flores200_en2x flores200_x2en afrimgsm injongo_slots --limit 100 --run-id afri-sft-gen100) ;;
      *) echo "unknown suite $suite" >&2; exit 2 ;;
    esac
    log=logs/$m.$suite.log
    echo "$(date -u +%FT%TZ) START $m $suite (log $log)"
    if "$PY" -m eval.runner --model "$m" --language-set $LANGSET "${args[@]}" --resume >>"$log" 2>&1; then
      echo "$(date -u +%FT%TZ) DONE  $m $suite"
    else
      echo "$(date -u +%FT%TZ) FAIL  $m $suite (exit $?; see $log)"
      failed+=("$m/$suite")
    fi
  done
done

((${#failed[@]})) && { echo "failed: ${failed[*]}"; exit 1; }
echo "all done"
