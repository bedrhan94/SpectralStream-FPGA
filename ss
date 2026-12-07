#!/usr/bin/env bash
# Command dispatcher for the job records in configs/ (the first tokens of each recorded "cmd").
#
#   ./ss v3 py <script> [args]      run a Python script in the v3 environment
#   ./ss cd py <script> [args]      run a Python script in the EuroSAT-MS (cd) environment
#   ./ss <command> [args]           run a pipeline command in the environment selected by SS_MODE (default v3):
#       train        software/training/train_geo.py            float training (EuroSAT-MS, So2Sat)
#       pipe         software/integer_reference/orig_pipeline.py  PTQ / QAT / HAWQ / mixed precision and export
#       fetch        scripts/fetch_dataset.py                  EuroSAT download with checksums
#       prepare_ms   software/preprocessing/prepare_eurosat_ms.py
#       msq          software/preprocessing/ms_input_quant.py
#       eval         scripts/final_eval.py                     integer-model evaluation (EuroSAT-MS)
#       arms         software/quantization/arms.py
# scripts/job_command.py translates a recorded job into this form.
set -euo pipefail
ROOT=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
mode=${SS_MODE:-v3}
if [[ ${1:-} == v3 || ${1:-} == cd ]]; then
    mode=$1
    shift
fi
# shellcheck source=env.sh
source "$ROOT/env.sh" "$mode"
cmd=${1:-}
[[ -n $cmd ]] || { sed -n 2,14p "$0"; exit 2; }
shift
case $cmd in
    py) exec "$SATX_PY" "$@" ;;
    train) exec "$SATX_PY" "$ROOT/software/training/train_geo.py" "$@" ;;
    pipe) exec "$SATX_PY" "$ROOT/software/integer_reference/orig_pipeline.py" "$@" ;;
    fetch) exec "$SATX_PY" "$ROOT/scripts/fetch_dataset.py" "$@" ;;
    prepare_ms) exec "$SATX_PY" "$ROOT/software/preprocessing/prepare_eurosat_ms.py" "$@" ;;
    msq) exec "$SATX_PY" "$ROOT/software/preprocessing/ms_input_quant.py" "$@" ;;
    eval) exec "$SATX_PY" "$ROOT/scripts/final_eval.py" "$@" ;;
    arms) exec "$SATX_PY" "$ROOT/software/quantization/arms.py" "$@" ;;
    *) echo "ss: unknown command '$cmd' (see the header of this file)" >&2; exit 2 ;;
esac
