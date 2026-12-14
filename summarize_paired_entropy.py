"""CPU-only paired analysis. Each checkpoint update is one experimental unit."""

import argparse
import json
import math
from pathlib import Path


def mean(values):
    return sum(values) / len(values) if values else None


def pearson(x, y):
    if len(x) < 2:
        return None
    mx, my = mean(x), mean(y)
    dx, dy = [v - mx for v in x], [v - my for v in y]
    scale = math.sqrt(sum(v * v for v in dx) * sum(v * v for v in dy))
    return sum(a * b for a, b in zip(dx, dy)) / scale if scale else None


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        for i in order[start:stop]:
            result[i] = (start + stop - 1) / 2
        start = stop
    return result


def match(left, right, atol):
    for key in ("checkpoint", "start_step", "end_step", "microbatches", "applied_lr",
                "select_ratio", "cov_coef", "reference_model"):
        if left[key] != right[key]:
            raise ValueError(f"mismatched experiment metadata: {key}")
    if left.get("optimizer_resume_info") != right.get("optimizer_resume_info"):
        raise ValueError("mismatched restored optimizer counters")
    a, b = left["token_records"], right["token_records"]
    if not a or len(a) != len(b):
        raise ValueError("missing or mismatched token records")
    for x, y in zip(a, b):
        for key in ("microbatch", "sequence", "position", "token_id", "selected",
                    "gate_eligible", "effective_gated"):
            if x[key] != y[key]:
                raise ValueError(f"mismatched token identity/group: {key}")
        for key in ("entropy_before", "covariance", "advantage", "chosen_logp",
                    "normalized_weight", "on_penalty_coefficient"):
            if not math.isfinite(x[key]) or not math.isfinite(y[key]) or abs(x[key] - y[key]) > atol:
                raise ValueError(f"mismatched/nonfinite before-update value: {key}")
        if not math.isfinite(x["entropy_after"]) or not math.isfinite(y["entropy_after"]):
            raise ValueError("nonfinite entropy after update")


def validate_control(on, control, atol=1e-5):
    match(on, control, atol)
    errors = [abs(x["entropy_after"] - y["entropy_after"])
              for x, y in zip(on["token_records"], control["token_records"])]
    result = {"passed": max(errors) <= atol, "max_entropy_after_absolute_error": max(errors),
              "mean_entropy_after_absolute_error": mean(errors), "absolute_tolerance": atol}
    if not result["passed"]:
        raise ValueError(f"same-objective control replay failed: {result}")
    return result


def analyze(on, off, control, atol=1e-5):
    check = validate_control(on, control, atol)
    match(on, off, atol)
    rows = []
    for a, b in zip(on["token_records"], off["token_records"]):
        row = dict(a)
        row.update(entropy_after_on=a["entropy_after"], entropy_after_off=b["entropy_after"],
                   drop_off=a["entropy_before"] - b["entropy_after"],
                   drop_on=a["entropy_before"] - a["entropy_after"],
                   mitigation=a["entropy_after"] - b["entropy_after"])
        rows.append(row)

    def group(selected):
        return {"tokens": len(selected), **{
            field + "_mean": mean([r[field] for r in selected])
            for field in ("entropy_before", "entropy_after_on", "entropy_after_off",
                          "drop_on", "drop_off", "mitigation", "covariance")}}

    groups = {"all": rows,
              "effective_gated": [r for r in rows if r["effective_gated"]],
              "non_effective_gated": [r for r in rows if not r["effective_gated"]],
              "eligible_zero_weight": [r for r in rows if r["gate_eligible"] and not r["effective_gated"]]}
    # Use all positive-advantage tokens; this 20% descriptive grouping is NOT
    # the loss's 1% Top-K gate. Never split equal covariance scores by index.
    positive = [r for r in rows if r["advantage"] > 0]
    values = sorted(r["covariance"] for r in positive)
    low = values[int(.2 * (len(values) - 1))] if values else None
    high = values[int(.8 * (len(values) - 1))] if values else None
    quantiles = {"definition": "pooled positive-advantage covariance, strict bottom/top 20% cutoffs; ties excluded",
                 "low_cutoff": low, "high_cutoff": high,
                 "low": group([r for r in positive if r["covariance"] < low]),
                 "high": group([r for r in positive if r["covariance"] > high]),
                 "spearman_covariance_vs_drop_off": pearson(
                     ranks([r["covariance"] for r in positive]), ranks([r["drop_off"] for r in positive]))}
    return {"schema_version": 1, "checkpoint": on["checkpoint"], "start_step": on["start_step"],
            "control_validation": check, "groups": {k: group(v) for k, v in groups.items()},
            "positive_advantage_covariance_analysis": quantiles,
            "interpretation": "positive mitigation = larger post-update entropy with penalty ON; not guaranteed",
            "inference_limit": "one checkpoint-local update; no token-iid CI or historical-reference reconstruction",
            "reference_policy": on.get("reference_policy"), "token_records": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir")
    parser.add_argument("--control-only", action="store_true")
    parser.add_argument("--atol", type=float, default=1e-5)
    args = parser.parse_args()
    root = Path(args.experiment_dir)
    def load(branch):
        return json.loads((root / branch / "result.json").read_text(encoding="utf-8"))
    on, control = load("on"), load("control")
    if args.control_only:
        print(json.dumps(validate_control(on, control, args.atol), indent=2))
        return
    result = analyze(on, load("off"), control, args.atol)
    path = root / "paired_entropy_summary.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    for name, group in result["groups"].items():
        print(name, "tokens=", group["tokens"], "drop_OFF=", group["drop_off_mean"],
              "drop_ON=", group["drop_on_mean"], "mitigation=", group["mitigation_mean"])
    print("Saved:", path)


if __name__ == "__main__":
    main()
