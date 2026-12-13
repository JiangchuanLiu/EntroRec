#!/usr/bin/env bash
set -euo pipefail

# Full revised EntroRec ranking evaluation. By default every test user is
# evaluated. Set LIMIT only when a smaller diagnostic run is desired.

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

category="${CATEGORY:-Industrial_and_Scientific}"
# Replace the placeholder with the local EntroRec checkpoint directory,
# or provide it through EXP_NAME when launching this script.
exp_name="${EXP_NAME:-/path/to/EntroRec/checkpoint}"
if [[ "$exp_name" == "/path/to/EntroRec/checkpoint" ]]; then
    echo "ERROR: replace /path/to/EntroRec/checkpoint or set EXP_NAME to your local EntroRec checkpoint directory." >&2
    exit 1
fi
python_bin="${PYTHON_BIN:-python}"

test_file="${TEST_FILE:-./data/Amazon/test/Industrial_and_Scientific_5_1996-10-2018-11.csv}"
info_file="${INFO_FILE:-./data/Amazon/info/Industrial_and_Scientific_5_1996-10-2018-11.txt}"
head_titles_path="${HEAD_TITLES_PATH:-./data/Amazon/train/Industrial_and_Scientific_head_titles.json}"

mode="${MODE:-beam}"
num_candidates="${NUM_CANDIDATES:-20}"
limit="${LIMIT:-}"
seed="${SEED:-42}"

model_dir="${exp_name%/}"
model_name="$(basename "$model_dir")"
if [[ "$model_name" == "final_checkpoint" ]]; then
    model_name="$(basename "$(dirname "$model_dir")")"
fi
model_name="${model_name// /_}"
run_scope="full"
if [[ -n "$limit" ]]; then
    run_scope="test${limit}"
fi

output_json="${OUTPUT_JSON:-./diagnostics/${model_name}_beam_${run_scope}_results.json}"
metrics_json="${METRICS_JSON:-./diagnostics/${model_name}_beam_${run_scope}_metrics.json}"

limit_args=()
if [[ -n "$limit" ]]; then
    if [[ ! "$limit" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: LIMIT must be a positive integer when provided: $limit" >&2
        exit 1
    fi
    limit_args=(--limit "$limit")
fi

for required_file in "$test_file" "$info_file" "$head_titles_path"; do
    if [[ ! -f "$required_file" ]]; then
        echo "ERROR: required file not found: $required_file" >&2
        exit 1
    fi
done
if [[ ! -d "$exp_name" ]]; then
    echo "ERROR: model directory not found: $exp_name" >&2
    exit 1
fi
if [[ "$mode" != "beam" ]]; then
    echo "ERROR: this end-to-end metric test requires MODE=beam" >&2
    exit 1
fi
for new_file in "$output_json" "$metrics_json"; do
    if [[ -e "$new_file" ]]; then
        echo "ERROR: refusing to overwrite existing file: $new_file" >&2
        exit 1
    fi
done

mkdir -p "$(dirname "$output_json")" "$(dirname "$metrics_json")"

echo "Model: $exp_name"
echo "Model name: $model_name"
echo "Mode: $mode"
echo "Examples: ${limit:-all users in the test file}"
echo "Candidates per example: $num_candidates"
echo "Inference output: $output_json"
echo "Metrics output: $metrics_json"

"$python_bin" -u evaluate_revised.py \
    --base-model "$exp_name" \
    --info-file "$info_file" \
    --test-data "$test_file" \
    --category "$category" \
    --output "$output_json" \
    --mode "$mode" \
    --num-candidates "$num_candidates" \
    "${limit_args[@]}" \
    --seed "$seed"

"$python_bin" -u calc_revised.py \
    --path "$output_json" \
    --item-path "$info_file" \
    --head-titles-path "$head_titles_path" \
    --output "$metrics_json"

echo "Revised inference and strict metric validation finished successfully."
