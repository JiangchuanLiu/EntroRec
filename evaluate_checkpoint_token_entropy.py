"""Evaluate full-vocabulary token entropy across saved training checkpoints.

EntroRec measures token-level predictive entropy over the full vocabulary:
H(pi(.|s)) = -sum_v pi(v|s) log pi(v|s).

For fair checkpoint comparisons, every checkpoint is evaluated with teacher
forcing on the same held-out users and ground-truth item-title prefixes. The
main aggregate excludes EOS; a second aggregate including EOS is also saved.
No decoding constraint or logits processor is applied to the entropy logits.
"""

import argparse
import gc
import json
import math
import random
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import EvalD3Dataset


CATEGORY_NAMES = {
    "Industrial_and_Scientific": "industrial and scientific items",
    "Toys_and_Games": "toys and games",
    "Yelp": "restaurants",
}


def checkpoint_step(path):
    match = re.fullmatch(r"checkpoint-(\d+)", Path(path).name)
    if not match:
        raise ValueError(f"Invalid checkpoint directory name: {path}")
    return int(match.group(1))


def discover_checkpoints(model_dir, selection):
    checkpoints = [
        path for path in Path(model_dir).glob("checkpoint-*")
        if path.is_dir() and re.fullmatch(r"checkpoint-\d+", path.name)
    ]
    checkpoints.sort(key=checkpoint_step)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint-* directories found under {model_dir}")
    if selection == "endpoints" and len(checkpoints) > 1:
        checkpoints = [checkpoints[0], checkpoints[-1]]
    return checkpoints


def load_or_create_indices(path, dataset_size, num_users, seed):
    if num_users <= 0:
        raise ValueError("--num-users must be positive")
    if num_users > dataset_size:
        raise ValueError(
            f"Requested {num_users} users, but the test dataset contains only {dataset_size}"
        )
    index_path = Path(path)
    if index_path.exists():
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        indices = payload.get("indices")
        expected = {
            "dataset_size": dataset_size,
            "num_users": num_users,
            "seed": seed,
        }
        for key, value in expected.items():
            if payload.get(key) != value:
                raise ValueError(
                    f"Existing index file has {key}={payload.get(key)!r}, expected {value!r}: "
                    f"{index_path}"
                )
        if not isinstance(indices, list) or len(indices) != num_users:
            raise ValueError(f"Malformed indices in {index_path}")
    else:
        indices = sorted(random.Random(seed).sample(range(dataset_size), num_users))
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps({
            "dataset_size": dataset_size,
            "num_users": num_users,
            "seed": seed,
            "indices": indices,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    if len(set(indices)) != len(indices) or any(i < 0 or i >= dataset_size for i in indices):
        raise ValueError(f"Index file contains duplicate or out-of-range indices: {index_path}")
    return indices


def pad_batch(records, pad_token_id, device):
    max_length = max(len(record["input_ids"]) for record in records)
    input_rows, attention_rows, label_rows = [], [], []
    for record in records:
        padding = max_length - len(record["input_ids"])
        input_rows.append([pad_token_id] * padding + record["input_ids"])
        attention_rows.append([0] * padding + record["attention_mask"])
        label_rows.append([-100] * padding + record["labels"])
    return (
        torch.tensor(input_rows, dtype=torch.long, device=device),
        torch.tensor(attention_rows, dtype=torch.long, device=device),
        torch.tensor(label_rows, dtype=torch.long, device=device),
    )


def entropy_from_logits(logits):
    logits = logits.float()
    log_normalizer = torch.logsumexp(logits, dim=-1)
    probabilities = torch.softmax(logits, dim=-1)
    return log_normalizer - (probabilities * logits).sum(dim=-1)


def aggregate(values, token_sum, token_count, vocab_size):
    if not values or token_count == 0:
        raise ValueError("No valid completion tokens were available for entropy calculation")
    tensor = torch.tensor(values, dtype=torch.float64)
    token_weighted_mean = token_sum / token_count
    return {
        "user_mean": tensor.mean().item(),
        "user_population_std": tensor.std(unbiased=False).item(),
        "user_min": tensor.min().item(),
        "user_max": tensor.max().item(),
        "token_weighted_mean": token_weighted_mean,
        "normalized_token_weighted_mean": token_weighted_mean / math.log(vocab_size),
        "num_users": len(values),
        "num_tokens": token_count,
    }


def read_training_state(checkpoint):
    state_path = checkpoint / "trainer_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    step = state.get("global_step", checkpoint_step(checkpoint))
    max_steps = state.get("max_steps")
    return {
        "global_step": step,
        "max_steps": max_steps,
        "progress": step / max_steps if max_steps else None,
        "epoch": state.get("epoch"),
    }


def evaluate_checkpoint(checkpoint, dataset, indices, tokenizer, batch_size, device):
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        torch_dtype=dtype,
        local_files_only=True,
    ).to(device).eval()
    model.config.pad_token_id = tokenizer.pad_token_id
    vocab_size = model.config.vocab_size
    eos_token_id = tokenizer.eos_token_id

    excluding_eos_values, including_eos_values = [], []
    excluding_eos_sum = including_eos_sum = 0.0
    excluding_eos_count = including_eos_count = 0
    per_user = []

    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]
        records = [dataset[index] for index in batch_indices]
        input_ids, attention_mask, labels = pad_batch(
            records, tokenizer.pad_token_id, device
        )
        completion_lengths = (labels != -100).sum(dim=1)
        max_completion = int(completion_lengths.max().item())
        if max_completion == 0:
            raise ValueError(f"Batch beginning at {start} has no completion tokens")

        with torch.inference_mode():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                logits_to_keep=max_completion + 1,
                use_cache=False,
            )
            # The last model logit predicts a token beyond the supplied sequence.
            # The preceding max_completion logits align with the right-aligned
            # completion labels below.
            predictor_logits = outputs.logits[:, :-1, :]
            if predictor_logits.size(1) != max_completion:
                raise RuntimeError(
                    "The model did not honor logits_to_keep as expected: "
                    f"received {outputs.logits.size(1)} positions for "
                    f"max_completion={max_completion}"
                )
            entropy = entropy_from_logits(predictor_logits)

        aligned_labels = labels[:, -max_completion:]
        valid_with_eos = aligned_labels != -100
        valid_without_eos = valid_with_eos & (aligned_labels != eos_token_id)

        for row, test_index in enumerate(batch_indices):
            entropy_row = entropy[row]
            with_eos = entropy_row[valid_with_eos[row]]
            without_eos = entropy_row[valid_without_eos[row]]
            if without_eos.numel() == 0:
                raise ValueError(f"test_index={test_index} has no non-EOS completion tokens")
            mean_with = with_eos.mean().item()
            mean_without = without_eos.mean().item()
            including_eos_values.append(mean_with)
            excluding_eos_values.append(mean_without)
            including_eos_sum += with_eos.sum().item()
            excluding_eos_sum += without_eos.sum().item()
            including_eos_count += with_eos.numel()
            excluding_eos_count += without_eos.numel()
            per_user.append({
                "test_index": test_index,
                "mean_entropy_excluding_eos": mean_without,
                "mean_entropy_including_eos": mean_with,
                "tokens_excluding_eos": without_eos.numel(),
                "tokens_including_eos": with_eos.numel(),
            })

        completed = min(start + batch_size, len(indices))
        if completed == len(indices) or completed % max(20, batch_size) == 0:
            print(f"  users {completed}/{len(indices)}", flush=True)

        del outputs, predictor_logits, entropy, input_ids, attention_mask, labels

    result = {
        "checkpoint": checkpoint.name,
        "checkpoint_path": str(checkpoint.resolve()),
        **read_training_state(checkpoint),
        "vocab_size": vocab_size,
        "entropy_excluding_eos": aggregate(
            excluding_eos_values, excluding_eos_sum, excluding_eos_count, vocab_size
        ),
        "entropy_including_eos": aggregate(
            including_eos_values, including_eos_sum, including_eos_count, vocab_size
        ),
        "per_user": per_user,
    }

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def atomic_write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--test-data", required=True)
    parser.add_argument("--category", required=True, choices=sorted(CATEGORY_NAMES))
    parser.add_argument("--output", required=True)
    parser.add_argument("--indices-file")
    parser.add_argument("--num-users", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=2560)
    parser.add_argument("--checkpoint-selection", choices=["all", "endpoints"], default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    checkpoints = discover_checkpoints(args.model_dir, args.checkpoint_selection)
    tokenizer = AutoTokenizer.from_pretrained(checkpoints[0], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    dataset = EvalD3Dataset(
        train_file=args.test_data,
        tokenizer=tokenizer,
        max_len=args.max_len,
        category=CATEGORY_NAMES[args.category],
        test=False,
        K=0,
        seed=args.seed,
    )
    output_path = Path(args.output).resolve()
    model_name = Path(args.model_dir).resolve().name
    indices_file = args.indices_file or str(
        output_path.parent / f"token_entropy_indices_seed{args.seed}_n{args.num_users}.json"
    )
    indices = load_or_create_indices(
        indices_file, len(dataset), args.num_users, args.seed
    )

    base_payload = {
        "schema_version": 1,
        "metric": "full_vocabulary_token_policy_entropy",
        "formula": "H(pi(.|s)) = -sum_v pi(v|s) log pi(v|s)",
        "evaluation_mode": "teacher_forced_ground_truth",
        "primary_aggregate": "entropy_excluding_eos.token_weighted_mean",
        "model_name": model_name,
        "model_dir": str(Path(args.model_dir).resolve()),
        "test_data": str(Path(args.test_data).resolve()),
        "category": args.category,
        "num_users": args.num_users,
        "seed": args.seed,
        "indices_file": str(Path(indices_file).resolve()),
        "batch_size": args.batch_size,
        "max_len": args.max_len,
        "checkpoint_selection": args.checkpoint_selection,
        "checkpoint_names": [path.name for path in checkpoints],
        "checkpoints": [],
    }

    if output_path.exists():
        if not args.resume:
            raise FileExistsError(
                f"Output already exists; use --resume to continue safely: {output_path}"
            )
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        identity_keys = ("model_dir", "test_data", "category", "num_users", "seed", "indices_file")
        for key in identity_keys:
            if payload.get(key) != base_payload.get(key):
                raise ValueError(
                    f"Cannot resume because {key} differs: existing={payload.get(key)!r}, "
                    f"current={base_payload.get(key)!r}"
                )
    else:
        payload = base_payload
        atomic_write(output_path, payload)

    completed = {record["checkpoint"] for record in payload["checkpoints"]}
    for number, checkpoint in enumerate(checkpoints, start=1):
        if checkpoint.name in completed:
            print(f"[{number}/{len(checkpoints)}] skip completed {checkpoint.name}", flush=True)
            continue
        print(f"[{number}/{len(checkpoints)}] evaluate {checkpoint.name}", flush=True)
        result = evaluate_checkpoint(
            checkpoint=checkpoint,
            dataset=dataset,
            indices=indices,
            tokenizer=tokenizer,
            batch_size=args.batch_size,
            device=args.device,
        )
        payload["checkpoints"].append(result)
        payload["checkpoints"].sort(key=lambda record: record["global_step"])
        atomic_write(output_path, payload)
        print(
            f"  saved step={result['global_step']} "
            f"entropy={result['entropy_excluding_eos']['token_weighted_mean']:.6f}",
            flush=True,
        )

    print(f"Saved entropy curve: {output_path}")


if __name__ == "__main__":
    main()
