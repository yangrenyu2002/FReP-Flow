#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 5 ] || [ "$#" -gt 6 ]; then
    echo "Usage: bash scripts/evaluate_fixed_protocol.sh MODEL_NAME CONFIG_NAME GENERATED_DIR CLASS_LIST OUTPUT_NAME [MAX_SAMPLES]" >&2
    exit 1
fi

model_name="$1"
config_name="$2"
generated_dir="$3"
class_list="$4"
output_name="$5"
max_samples="${6:-30720}"

python eval_fid.py \
    --model_name "$model_name" \
    --dataset "$config_name" \
    --num_to_cal "$max_samples" \
    --seed 0 \
    --class_list_path "$class_list" \
    --output_name "$output_name" \
    --image_root "$generated_dir"
