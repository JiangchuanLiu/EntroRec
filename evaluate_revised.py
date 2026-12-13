"""Auditable inference for the EntroRec revision experiments.

This script intentionally writes a new result schema and never overwrites the
historical ``final_result.json`` files.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessorList

from data import EvalD3Dataset
from LogitProcessor import ItemTrieLogitsProcessor


CATEGORY_NAMES = {
    "Industrial_and_Scientific": "industrial and scientific items",
    "Toys_and_Games": "toys and games",
    "Yelp": "restaurants",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_titles(info_path):
    lines = Path(info_path).read_text(encoding="utf-8").splitlines(keepends=True)
    return [line[:-len(line.split("\t")[-1])].strip() for line in lines]


def build_prefix_map(tokenizer, titles, prompt_prefix_length):
    prefix_map = {}
    for title in titles:
        token_ids = tokenizer(f'### Response:\n"{title}"\n').input_ids + [tokenizer.eos_token_id]
        for position in range(prompt_prefix_length, len(token_ids)):
            key = tuple(token_ids[:position] if position == prompt_prefix_length else token_ids[prompt_prefix_length:position])
            prefix_map.setdefault(key, set()).add(token_ids[position])
    return {key: sorted(values) for key, values in prefix_map.items()}


def generation_settings(mode, num_candidates, max_new_tokens, eos_token_id):
    common = dict(
        max_new_tokens=max_new_tokens,
        num_return_sequences=num_candidates,
        pad_token_id=eos_token_id,
        eos_token_id=eos_token_id,
        repetition_penalty=1.0,
        use_cache=True,
    )
    if mode == "sample":
        return GenerationConfig(
            **common, do_sample=True, num_beams=1, temperature=1.0,
            top_p=1.0, top_k=0,
        )
    return GenerationConfig(
        **common, do_sample=False, num_beams=num_candidates,
        temperature=1.0, top_p=1.0, top_k=0,
        length_penalty=0.0, early_stopping=False,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-model", required=True,
        help="Local model checkpoint directory; replace /path/to/EntroRec/checkpoint with your own path",
    )
    parser.add_argument("--info-file", required=True)
    parser.add_argument("--test-data", required=True)
    parser.add_argument("--category", required=True, choices=sorted(CATEGORY_NAMES))
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["sample", "beam"], required=True)
    parser.add_argument("--num-candidates", type=int, default=20)
    parser.add_argument(
        "--sample-batch-size", type=int, default=20,
        help="Number of sampled sequences generated at once; only used in sample mode",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--indices", nargs="*", type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    if args.num_candidates <= 0:
        parser.error("--num-candidates must be positive")
    if args.sample_batch_size <= 0:
        parser.error("--sample-batch-size must be positive")

    output_path = Path(args.output).resolve()
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    titles = read_titles(args.info_file)
    title_set = set(titles)
    prompt_prefix_length = 4 if "gpt2" in args.base_model.lower() else 3
    prefix_map = build_prefix_map(tokenizer, titles, prompt_prefix_length)
    dataset = EvalD3Dataset(
        train_file=args.test_data, tokenizer=tokenizer, max_len=2560,
        category=CATEGORY_NAMES[args.category], test=True, K=0, seed=args.seed,
    )
    all_records = dataset.get_all()
    indices = args.indices if args.indices else list(range(len(dataset)))
    if args.limit is not None:
        indices = indices[:args.limit]

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=torch.bfloat16, local_files_only=True,
    ).to("cuda").eval()
    model.config.pad_token_id = model.config.eos_token_id = tokenizer.eos_token_id
    generation_batch_size = (
        min(args.sample_batch_size, args.num_candidates)
        if args.mode == "sample" else args.num_candidates
    )
    config = generation_settings(
        args.mode, generation_batch_size, args.max_new_tokens, tokenizer.eos_token_id
    )
    results = []
    total_prefix_failures = 0

    for sequence_number, index in enumerate(indices):
        # A per-example generator makes sampling reproducible independently of
        # batching and keeps the constrained-prefix bookkeeping unambiguous.
        prompt_ids = dataset[index]["input_ids"]
        inputs = torch.tensor([prompt_ids], device="cuda")
        candidates = []
        prefix_failures = []
        generated_so_far = 0
        batch_number = 0
        while generated_so_far < args.num_candidates:
            current_batch_size = min(generation_batch_size, args.num_candidates - generated_so_far)
            batch_config = generation_settings(
                args.mode, current_batch_size, args.max_new_tokens, tokenizer.eos_token_id
            )
            processor = ItemTrieLogitsProcessor(
                prefix_map=prefix_map, prompt_length=len(prompt_ids),
                prompt_prefix_length=prompt_prefix_length,
                eos_token_id=tokenizer.eos_token_id,
            )
            generate_kwargs = dict(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                generation_config=batch_config,
                use_model_defaults=False,
                return_dict_in_generate=True,
                output_scores=True,
                logits_processor=LogitsProcessorList([processor]),
            )
            # The first batch preserves the earlier per-example seed. Later
            # batches use deterministic, non-overlapping seeds.
            batch_seed = args.seed + index + batch_number * 1_000_003
            torch.manual_seed(batch_seed)
            torch.cuda.manual_seed_all(batch_seed)
            with torch.inference_mode():
                generated = model.generate(**generate_kwargs)

            completion_ids = generated.sequences[:, len(prompt_ids):]
            sequence_scores = getattr(generated, "sequences_scores", None)
            for within_batch_index, token_tensor in enumerate(completion_ids):
                candidate_index = generated_so_far + within_batch_index
                token_ids = token_tensor.cpu().tolist()
                raw_text = tokenizer.decode(token_ids, skip_special_tokens=False)
                text = tokenizer.decode(token_ids, skip_special_tokens=True).split("Response:\n")[-1].strip()
                title = text.strip('"\n').strip()
                score = (
                    sequence_scores[within_batch_index].item()
                    if sequence_scores is not None else None
                )
                candidates.append({
                    "candidate_index": candidate_index,
                    "sample_batch_index": batch_number,
                    "within_batch_index": within_batch_index,
                    "batch_seed": batch_seed,
                    "text": text,
                    "title": title,
                    "valid": title in title_set,
                    "empty": title == "",
                    "sequence_score": score,
                    "token_ids": token_ids,
                    "raw_text": raw_text,
                })
            prefix_failures.extend(processor.invalid_prefix_events)
            generated_so_far += current_batch_size
            batch_number += 1

        seen = set()
        recommendation_list = []
        for candidate in candidates:
            if candidate["valid"] and candidate["title"] not in seen:
                seen.add(candidate["title"])
                recommendation_list.append(candidate["title"])
        total_prefix_failures += len(prefix_failures)
        source = all_records[index]
        results.append({
            "test_index": index,
            "input": source["input"],
            "output": source["output"],
            "candidates": candidates,
            "recommendation_list": recommendation_list,
            "valid_count": sum(c["valid"] for c in candidates),
            "unique_valid_count": len(recommendation_list),
            "empty_count": sum(c["empty"] for c in candidates),
            "generation_batches": batch_number,
            "prefix_failures": prefix_failures,
        })
        print(f"[{sequence_number + 1}/{len(indices)}] index={index} "
              f"valid={results[-1]['valid_count']} unique={len(recommendation_list)} "
              f"empty={results[-1]['empty_count']} batches={batch_number} "
              f"prefix_failures={len(prefix_failures)}",
              flush=True)

    payload = {
        "schema_version": 1,
        "configuration": {
            "base_model": str(Path(args.base_model).resolve()),
            "info_file": str(Path(args.info_file).resolve()),
            "test_data": str(Path(args.test_data).resolve()),
            "category": args.category,
            "mode": args.mode,
            "seed": args.seed,
            "num_candidates": args.num_candidates,
            "sample_batch_size": generation_batch_size if args.mode == "sample" else None,
            "max_new_tokens": args.max_new_tokens,
            "use_model_defaults": False,
            "generation_config": config.to_dict(),
            "indices": indices,
        },
        "summary": {
            "examples": len(results),
            "candidate_slots": len(results) * args.num_candidates,
            "valid_candidates": sum(r["valid_count"] for r in results),
            "empty_candidates": sum(r["empty_count"] for r in results),
            "prefix_failures": total_prefix_failures,
        },
        "results": results,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
