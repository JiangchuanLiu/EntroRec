#!/usr/bin/env bash
set -euo pipefail

# Run from the EntroRec project root. Set both paths here or via environment variables.
# MODEL_PATH is the original SFT reference. CHECKPOINT is an intermediate
# EntroRec training checkpoint with optimizer and scheduler state.
model_path="${MODEL_PATH:-/path/to/SFT/model}"
checkpoint="${CHECKPOINT:-/path/to/EntroRec/checkpoint-XXX}"
if [[ "$model_path" == "/path/to/SFT/model" || ! -d "$model_path" ]]; then
    echo "ERROR: set MODEL_PATH to the original SFT model directory." >&2
    exit 1
fi
if [[ "$checkpoint" == "/path/to/EntroRec/checkpoint-XXX" || ! -d "$checkpoint" ]]; then
    echo "ERROR: set CHECKPOINT to an intermediate EntroRec checkpoint directory." >&2
    exit 1
fi
options="${TRAINING_OPTIONS:-./paired_entropy_training_options.json}"
config="${ACCELERATE_CONFIG:-./config/zero2_opt.yaml}"
output="${EXPERIMENT_DIR:-./diagnostics/$(basename "$(dirname "$checkpoint")")_$(basename "$checkpoint")_paired_entropy}"
python_bin="${PYTHON_BIN:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export WANDB_MODE=disabled

if [[ -e "$output" ]]; then
    echo "ERROR: output already exists; choose a new EXPERIMENT_DIR: $output" >&2
    exit 1
fi
for file in "$options" "$config" "$checkpoint/training_args.bin"; do
    if [[ ! -f "$file" ]]; then
        echo "ERROR: missing file: $file" >&2
        exit 1
    fi
done

# Check native checkpoint resume compatibility before starting GPU work.
"$python_bin" -c 'import torch, transformers; from packaging.version import Version as V; assert not (V(transformers.__version__) >= V("4.57") and V(torch.__version__.split("+")[0]) < V("2.6")), "Native resume needs torch >=2.6 with Transformers >=4.57; use a separate compatible environment, do not bypass its security guard"'

# Native Trainer handles model, Adam, scheduler, clipping, and the FULL
# saved gradient_accumulation_steps. Never set max_steps=1 (changes schedule).
for branch in on control off; do
    "$python_bin" -m accelerate.commands.launch \
        --config_file "$config" --num_processes 1 \
        --main_process_port "${MAIN_PROCESS_PORT:-29509}" \
        paired_entropy_checkpoint.py \
        --checkpoint "$checkpoint" --experiment-dir "$output" \
        --branch "$branch" --training-options "$options" \
        --reference-model "$model_path" \
        --select-ratio "${SELECT_RATIO:-0.01}" --cov-coef "${COV_COEF:-0.02}"
    if [[ "$branch" == control ]]; then
        "$python_bin" summarize_paired_entropy.py "$output" --control-only
    fi
done
"$python_bin" summarize_paired_entropy.py "$output"
