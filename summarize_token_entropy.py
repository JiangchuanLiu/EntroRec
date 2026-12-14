"""Summarize a checkpoint token-entropy result into a table, JSON, and CSV."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def validate_and_sort(data):
    if data.get("metric") != "full_vocabulary_token_policy_entropy":
        raise ValueError("Input is not a checkpoint token-entropy result")
    expected = data.get("checkpoint_names", [])
    rows = data.get("checkpoints", [])
    if not rows:
        raise ValueError("Input contains no completed checkpoints")
    completed = [row["checkpoint"] for row in rows]
    missing = sorted(set(expected) - set(completed))
    if missing:
        raise ValueError(f"Result is incomplete; missing checkpoints: {missing}")
    return sorted(rows, key=lambda row: row["global_step"])


def paired_change(first, last):
    first_users = {
        row["test_index"]: row["mean_entropy_excluding_eos"]
        for row in first.get("per_user", [])
    }
    last_users = {
        row["test_index"]: row["mean_entropy_excluding_eos"]
        for row in last.get("per_user", [])
    }
    common = sorted(set(first_users) & set(last_users))
    if not common:
        return None
    differences = [last_users[index] - first_users[index] for index in common]
    mean_difference = statistics.mean(differences)
    sample_std = statistics.stdev(differences) if len(differences) > 1 else 0.0
    standard_error = sample_std / math.sqrt(len(differences)) if differences else 0.0
    return {
        "num_paired_users": len(common),
        "mean_user_entropy_change": mean_difference,
        "sample_std_of_change": sample_std,
        "standard_error": standard_error,
        "normal_approx_95_percent_ci": [
            mean_difference - 1.96 * standard_error,
            mean_difference + 1.96 * standard_error,
        ],
        "fraction_users_entropy_decreased": sum(value < 0 for value in differences) / len(differences),
    }


def build_summary(data, rows):
    curve = []
    for row in rows:
        excluding = row["entropy_excluding_eos"]
        including = row["entropy_including_eos"]
        curve.append({
            "checkpoint": row["checkpoint"],
            "global_step": row["global_step"],
            "max_steps": row.get("max_steps"),
            "progress": row.get("progress"),
            "token_entropy": excluding["token_weighted_mean"],
            "normalized_token_entropy": excluding["normalized_token_weighted_mean"],
            "user_mean": excluding["user_mean"],
            "user_population_std": excluding["user_population_std"],
            "num_users": excluding["num_users"],
            "num_tokens": excluding["num_tokens"],
            "token_entropy_including_eos": including["token_weighted_mean"],
        })

    first, last = curve[0], curve[-1]
    absolute_change = last["token_entropy"] - first["token_entropy"]
    relative_change = absolute_change / first["token_entropy"] * 100
    return {
        "schema_version": 1,
        "source_model": data.get("model_name"),
        "source_result": data.get("model_dir"),
        "evaluation_mode": data.get("evaluation_mode"),
        "num_users": data.get("num_users"),
        "primary_metric": "entropy_excluding_eos.token_weighted_mean",
        "checkpoint_count": len(curve),
        "curve": curve,
        "first_to_last_change": {
            "first_checkpoint": first["checkpoint"],
            "last_checkpoint": last["checkpoint"],
            "first_token_entropy": first["token_entropy"],
            "last_token_entropy": last["token_entropy"],
            "absolute_change": absolute_change,
            "relative_change_percent": relative_change,
        },
        "paired_user_change": paired_change(rows[0], rows[-1]),
    }


def write_csv(path, curve):
    fieldnames = list(curve[0].keys())
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(curve)


def print_table(summary):
    print(f"Model: {summary['source_model']}")
    print(f"Evaluation mode: {summary['evaluation_mode']}")
    print(f"Users: {summary['num_users']}")
    print(f"Primary metric: {summary['primary_metric']}\n")
    header = (
        f"{'Checkpoint':<20}{'Step':>9}{'Progress':>11}{'TokenEnt':>12}"
        f"{'NormEnt':>12}{'UserMean':>12}{'Std':>12}{'Tokens':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in summary["curve"]:
        progress = row["progress"]
        progress_text = f"{progress:.1%}" if progress is not None else "N/A"
        print(
            f"{row['checkpoint']:<20}{row['global_step']:>9}{progress_text:>11}"
            f"{row['token_entropy']:>12.6f}{row['normalized_token_entropy']:>12.6f}"
            f"{row['user_mean']:>12.6f}{row['user_population_std']:>12.6f}"
            f"{row['num_tokens']:>10}"
        )
    change = summary["first_to_last_change"]
    print("\nFirst-to-last token entropy change")
    print(f"  {change['first_checkpoint']}: {change['first_token_entropy']:.6f}")
    print(f"  {change['last_checkpoint']}: {change['last_token_entropy']:.6f}")
    print(f"  Absolute change: {change['absolute_change']:.6f}")
    print(f"  Relative change: {change['relative_change_percent']:.2f}%")
    paired = summary.get("paired_user_change")
    if paired:
        low, high = paired["normal_approx_95_percent_ci"]
        print("\nPaired user-level first-to-last change")
        print(f"  Paired users: {paired['num_paired_users']}")
        print(f"  Mean change: {paired['mean_user_entropy_change']:.6f}")
        print(f"  Approx. 95% CI: [{low:.6f}, {high:.6f}]")
        print(
            "  Users with decreased entropy: "
            f"{paired['fraction_users_entropy_decreased']:.2%}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", help="Full checkpoint token-entropy JSON")
    parser.add_argument("--summary-json")
    parser.add_argument("--csv")
    args = parser.parse_args()

    result_path = Path(args.result).resolve()
    data = json.loads(result_path.read_text(encoding="utf-8"))
    rows = validate_and_sort(data)
    summary = build_summary(data, rows)
    summary_path = Path(args.summary_json).resolve() if args.summary_json else result_path.with_name(
        result_path.stem + "_summary.json"
    )
    csv_path = Path(args.csv).resolve() if args.csv else result_path.with_name(
        result_path.stem + "_summary.csv"
    )
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(csv_path, summary["curve"])
    print_table(summary)
    print(f"\nSaved summary JSON: {summary_path}")
    print(f"Saved summary CSV: {csv_path}")


if __name__ == "__main__":
    main()
