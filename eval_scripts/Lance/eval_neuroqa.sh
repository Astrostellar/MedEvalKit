#!/usr/bin/env bash
set -euo pipefail

# Run from any directory with the MedEvalKit and Lance dependencies available.
# EVAL_DATASETS=NeuroQA-BraTS-GLI or NeuroQA-BraTS-MEN selects one test split.
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
mode=${1:-video} # images or video
model_name=${2:-${MODEL_NAME:-Lance}}

model_path=${MODEL_PATH:-"${LANCE_ROOT:-$root/../Lance}/downloads/Lance_3B_Video"}
datasets_path=${DATASETS_PATH:-"$root/../../data/NeuroQA"}
output_path=${OUTPUT_PATH:-"$root/eval_results/Lance/$(basename "$model_path")/$mode"}

entrypoint="$root/eval.py"

exec "${PYTHON:-python}" "$entrypoint" \
    --eval_datasets "${EVAL_DATASETS:-NeuroQA}" \
    --datasets_path "$datasets_path" \
    --modalities "$mode" \
    --model_name "$model_name" \
    --model_path "$model_path" \
    --output_path "$output_path" \
    --use_vllm False \
    --max_image_num 32 \
    --max_new_tokens "${MAX_NEW_TOKENS:-256}" \
    --temperature 0 --top_p 1 --seed 42
