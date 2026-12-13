"""Strict metric calculation for ``evaluate_revised.py`` beam outputs.

This script intentionally does not support the historical ``predict`` schema.
It validates the revised result before calculating ranking metrics, so empty,
invalid, duplicate, or too-short recommendation lists cannot be hidden.
"""

import argparse
import json
import math
from pathlib import Path


DEFAULT_TOPK = (1, 3, 5, 10, 20)


def clean_title(value):
    return str(value).strip().strip('"').strip()


def load_catalog(path):
    catalog_path = Path(path)
    titles = []
    for line in catalog_path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        title = "\t".join(parts[:-1]).strip() if len(parts) > 1 else line.strip()
        if title:
            titles.append(title)
    if not titles:
        raise ValueError(f"No item titles found in {catalog_path}")
    return set(titles)


def load_head_titles(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("head titles file must contain a JSON list")
    return {clean_title(title) for title in data}


def parse_topk(value):
    values = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not values or any(k <= 0 for k in values):
        raise argparse.ArgumentTypeError("top-k must contain positive integers")
    if tuple(sorted(set(values))) != values:
        raise argparse.ArgumentTypeError("top-k must be unique and increasing")
    return values


def extract_target(value):
    if isinstance(value, list):
        if not value:
            raise ValueError("ground-truth output list is empty")
        value = value[0]
    title = clean_title(value)
    if not title:
        raise ValueError("ground-truth title is empty")
    return title


def calculate(path, item_path, head_titles_path, output, topk=DEFAULT_TOPK):
    result_path = Path(path)
    output_path = Path(output)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

    payload = json.loads(result_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Input is not a schema_version=1 revised inference result")
    configuration = payload.get("configuration", {})
    if configuration.get("mode") != "beam":
        raise ValueError("Ranking metrics require a revised result generated with --mode beam")
    if configuration.get("generation_config", {}).get("do_sample") is not False:
        raise ValueError("Ranking metrics require deterministic generation (do_sample=false)")

    results = payload.get("results")
    if not isinstance(results, list) or not results:
        raise ValueError("Input contains no result records")
    if payload.get("summary", {}).get("examples") != len(results):
        raise ValueError("summary.examples does not match the number of result records")

    catalog = load_catalog(item_path)
    head_titles = load_head_titles(head_titles_path)
    unknown_heads = sorted(head_titles - catalog)
    if unknown_heads:
        raise ValueError(
            f"head titles contain {len(unknown_heads)} titles absent from the item catalog; "
            f"first example: {unknown_heads[0]!r}"
        )

    max_k = max(topk)
    hit_sums = {k: 0.0 for k in topk}
    ndcg_sums = {k: 0.0 for k in topk}
    tail_hit_sums = {k: 0.0 for k in topk}
    tail_ndcg_sums = {k: 0.0 for k in topk}
    mcd_sums = {k: 0.0 for k in topk}
    tail_sample_count = 0
    evaluated_indices = []

    for position, record in enumerate(results):
        test_index = record.get("test_index", position)
        evaluated_indices.append(test_index)
        if record.get("empty_count", 0) != 0:
            raise ValueError(f"test_index={test_index} contains empty candidates")
        if record.get("prefix_failures"):
            raise ValueError(f"test_index={test_index} contains prefix constraint failures")

        recommendations = record.get("recommendation_list")
        if not isinstance(recommendations, list):
            raise ValueError(f"test_index={test_index} has no recommendation_list")
        recommendations = [clean_title(title) for title in recommendations]
        if any(not title for title in recommendations):
            raise ValueError(f"test_index={test_index} has an empty recommendation title")
        if len(recommendations) != len(set(recommendations)):
            raise ValueError(f"test_index={test_index} has duplicate recommendations")
        invalid = [title for title in recommendations if title not in catalog]
        if invalid:
            raise ValueError(
                f"test_index={test_index} has {len(invalid)} titles absent from catalog; "
                f"first example: {invalid[0]!r}"
            )
        if len(recommendations) < max_k:
            raise ValueError(
                f"test_index={test_index} has only {len(recommendations)} valid unique "
                f"recommendations, fewer than required K={max_k}"
            )

        target = extract_target(record.get("output"))
        if target not in catalog:
            raise ValueError(f"test_index={test_index} ground truth is absent from catalog: {target!r}")
        is_tail = target not in head_titles
        if is_tail:
            tail_sample_count += 1

        try:
            rank = recommendations.index(target) + 1
        except ValueError:
            rank = None

        for k in topk:
            top_items = recommendations[:k]
            mcd_sums[k] += sum(title in head_titles for title in top_items) / k
            if rank is not None and rank <= k:
                hit_sums[k] += 1.0
                gain = 1.0 / math.log2(rank + 1)
                ndcg_sums[k] += gain
                if is_tail:
                    tail_hit_sums[k] += 1.0
                    tail_ndcg_sums[k] += gain

    sample_count = len(results)
    metrics = {
        "HR": [hit_sums[k] / sample_count for k in topk],
        "NDCG": [ndcg_sums[k] / sample_count for k in topk],
        "MCD": [mcd_sums[k] / sample_count for k in topk],
        "Tail_HR": [
            tail_hit_sums[k] / tail_sample_count if tail_sample_count else 0.0 for k in topk
        ],
        "Tail_NDCG": [
            tail_ndcg_sums[k] / tail_sample_count if tail_sample_count else 0.0 for k in topk
        ],
    }

    tolerance = 1e-12
    for index, k in enumerate(topk):
        if metrics["NDCG"][index] > metrics["HR"][index] + tolerance:
            raise AssertionError(f"NDCG@{k} cannot exceed HR@{k}")
        if metrics["Tail_NDCG"][index] > metrics["Tail_HR"][index] + tolerance:
            raise AssertionError(f"Tail-NDCG@{k} cannot exceed Tail-HR@{k}")

    report = {
        "schema_version": 1,
        "source_result": str(result_path.resolve()),
        "evaluation_mode": "strict_revised_beam",
        "TopK_settings": list(topk),
        "data_quality": {
            "samples": sample_count,
            "tail_samples": tail_sample_count,
            "empty_candidates": 0,
            "invalid_recommendations": 0,
            "duplicate_recommendations": 0,
            "short_recommendation_lists": 0,
            "evaluated_test_indices": evaluated_indices,
        },
        **metrics,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", required=True, help="Revised beam inference JSON")
    parser.add_argument("--item-path", required=True, help="Item catalog .txt file")
    parser.add_argument("--head-titles-path", required=True, help="Head-title JSON list")
    parser.add_argument("--output", required=True, help="New metrics JSON; must not already exist")
    parser.add_argument("--top-k", type=parse_topk, default=DEFAULT_TOPK, help="e.g. 1,3,5,10,20")
    args = parser.parse_args()

    report = calculate(
        path=args.path,
        item_path=args.item_path,
        head_titles_path=args.head_titles_path,
        output=args.output,
        topk=args.top_k,
    )
    print(json.dumps({
        "TopK_settings": report["TopK_settings"],
        "data_quality": report["data_quality"],
        "HR": report["HR"],
        "NDCG": report["NDCG"],
        "Tail_HR": report["Tail_HR"],
        "Tail_NDCG": report["Tail_NDCG"],
        "MCD": report["MCD"],
    }, ensure_ascii=False, indent=2))
    print(f"Saved metrics: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
