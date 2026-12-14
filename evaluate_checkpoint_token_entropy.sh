#!/usr/bin/env bash
set -euo pipefail

# Evaluate full-vocabulary token entropy across every checkpoint in one model.
# Required:
#   MODEL_DIR=./path/to/model_run ./evaluate_checkpoint_token_entropy.sh
#
# Defaults:
#   - 2000 fixed held-out users
#   - all checkpoint-* directories
#   - safe batch size 1
#   - automatic resume
#   - output name derived from MODEL_DIR

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

python_bin="${PYTHON_BIN:-python}"
model_dir="${MODEL_DIR:-}"
category="${CATEGORY:-Industrial_and_Scientific}"
test_data="${TEST_DATA:-./data/Amazon/test/Industrial_and_Scientific_5_1996-10-2018-11.csv}"

num_users="${NUM_USERS:-2000}"
seed="${SEED:-42}"
batch_size="${BATCH_SIZE:-1}"
max_len="${MAX_LEN:-2560}"
checkpoint_selection="${CHECKPOINT_SELECTION:-all}"
device="${DEVICE:-cuda:0}"
resume="${RESUME:-1}"

if [[ -z "$model_dir" ]]; then
    echo "ERROR: MODEL_DIR is required." >&2
    echo "Example: MODEL_DIR=./my_model_run ./evaluate_checkpoint_token_entropy.sh" >&2
    exit 1
fi
if [[ ! -d "$model_dir" ]]; then
    echo "ERROR: model directory not found: $model_dir" >&2
    exit 1
fi
if [[ ! -f "$test_data" ]]; then
    echo "ERROR: test data not found: $test_data" >&2
    exit 1
fi
if [[ ! -f "evaluate_checkpoint_token_entropy.py" ]]; then
    echo "ERROR: evaluate_checkpoint_token_entropy.py is not in the current directory." >&2
    exit 1
fi
if [[ ! -f "summarize_token_entropy.py" ]]; then
    echo "ERROR: summarize_token_entropy.py is not in the current directory." >&2
    exit 1
fi
if [[ ! "$num_users" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: NUM_USERS must be a positive integer: $num_users" >&2
    exit 1
fi
if [[ ! "$batch_size" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: BATCH_SIZE must be a positive integer: $batch_size" >&2
    exit 1
fi
if [[ "$checkpoint_selection" != "all" && "$checkpoint_selection" != "endpoints" ]]; then
    echo "ERROR: CHECKPOINT_SELECTION must be 'all' or 'endpoints'." >&2
    exit 1
fi
if [[ "$resume" != "0" && "$resume" != "1" ]]; then
    echo "ERROR: RESUME must be 0 or 1." >&2
    exit 1
fi

checkpoint_count="$(find "$model_dir" -maxdepth 1 -type d -name 'checkpoint-*' | wc -l)"
if [[ "$checkpoint_count" -eq 0 ]]; then
    echo "ERROR: no checkpoint-* directories found under: $model_dir" >&2
    exit 1
fi

normalized_model_dir="${model_dir%/}"
model_name="$(basename "$normalized_model_dir")"
if [[ "$model_name" == "final_checkpoint" ]]; then
    model_name="$(basename "$(dirname "$normalized_model_dir")")"
fi
model_name="${model_name// /_}"

output_dir="${OUTPUT_DIR:-./diagnostics}"
output_json="${OUTPUT_JSON:-${output_dir}/${model_name}_token_entropy_n${num_users}_${checkpoint_selection}.json}"
indices_file="${INDICES_FILE:-${output_dir}/${category}_token_entropy_indices_seed${seed}_n${num_users}.json}"

mkdir -p "$(dirname "$output_json")" "$(dirname "$indices_file")"

resume_args=()
if [[ "$resume" == "1" ]]; then
    resume_args=(--resume)
fi

echo "============================================================"
echo "Checkpoint token entropy evaluation"
echo "Model directory: $model_dir"
echo "Model name: $model_name"
echo "Checkpoints found: $checkpoint_count"
echo "Checkpoint selection: $checkpoint_selection"
echo "Category: $category"
echo "Test data: $test_data"
echo "Held-out users: $num_users"
echo "Shared indices: $indices_file"
echo "Batch size: $batch_size"
echo "Visible GPUs: $CUDA_VISIBLE_DEVICES"
echo "Internal device: $device"
echo "Resume: $resume"
echo "Output: $output_json"
echo "============================================================"

"$python_bin" -u evaluate_checkpoint_token_entropy.py \
    --model-dir "$model_dir" \
    --test-data "$test_data" \
    --category "$category" \
    --output "$output_json" \
    --indices-file "$indices_file" \
    --num-users "$num_users" \
    --seed "$seed" \
    --batch-size "$batch_size" \
    --max-len "$max_len" \
    --checkpoint-selection "$checkpoint_selection" \
    --device "$device" \
    "${resume_args[@]}"

"$python_bin" -u summarize_token_entropy.py "$output_json"

echo "============================================================"
echo "Token entropy evaluation finished successfully."
echo "Result: $output_json"
echo "Shared user indices: $indices_file"
echo "============================================================"
