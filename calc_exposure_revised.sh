#!/usr/bin/env bash
set -euo pipefail

# Run from the project directory. Only Python standard library is required.
# RESULT_JSON is the full evaluate_revised.py --mode beam output.
# Example: RESULT_JSON=./diagnostics/my_model_beam_full_results.json bash calc_exposure_revised.sh
result_json="${RESULT_JSON:-${1:-}}"
item_path="${ITEM_PATH:-./data/Amazon/info/Industrial_and_Scientific_5_1996-10-2018-11.txt}"
head_path="${HEAD_TITLES_PATH:-./data/Amazon/train/Industrial_and_Scientific_head_titles.json}"
top_k="${TOP_K:-5,10}"
output_dir="${OUTPUT_DIR:-./diagnostics}"
python_bin="${PYTHON_BIN:-python}"

if [[ -z "$result_json" ]]; then
    echo "Usage: RESULT_JSON=/path/to/full_beam_results.json bash $0" >&2
    exit 1
fi
for required_file in "$result_json" "$item_path" "$head_path" "calc_exposure_revised.py"; do
    if [[ ! -f "$required_file" ]]; then
        echo "ERROR: file not found: $required_file" >&2
        exit 1
    fi
done

"$python_bin" -u calc_exposure_revised.py \
    --path "$result_json" \
    --item-path "$item_path" \
    --head-titles-path "$head_path" \
    --top-k "$top_k" \
    --output-dir "$output_dir"
