"""Compare three selection rules on the same recorded OFF update (CPU)."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def topk_weights(scores, k):
    """Exact inclusion probabilities for uniform tie-breaking at rank k."""
    if not 1 <= k <= len(scores) or not all(map(math.isfinite, scores)):
        raise ValueError("Invalid K or nonfinite score")
    cutoff = sorted(scores, reverse=True)[k - 1]
    fraction = (k - sum(x > cutoff for x in scores)) / scores.count(cutoff)
    return [1.0 if x > cutoff else fraction if x == cutoff else 0.0 for x in scores]


def analyze(path):
    import torch
    data = json.loads(path.read_text())
    batches = defaultdict(dict)
    for r in data["token_records"]:
        key = (r["sequence"], r["position"])
        batch = batches[r["microbatch"]]
        if key in batch:
            raise ValueError(f"Duplicate coordinate: {key}")
        batch[key] = r
    totals = {name: [0., 0.] for name in ("covariance", "probability", "advantage")}
    files = sorted((path.parent / "on").glob("micro_*.pt"))
    if not files or len(files) != len(batches):
        raise ValueError(f"Missing or inconsistent ON microbatch files for {path}")
    for m, file in enumerate(files):
        if file.name != f"micro_{m:04d}.pt" or m not in batches:
            raise ValueError(f"Unexpected microbatch file {file}")
        probe = torch.load(file, map_location="cpu", weights_only=False)
        gate, inputs = probe["gate"], probe["inputs"]
        coords = inputs["completion_mask"].bool().nonzero().tolist()
        selected = gate["selected"].tolist()
        k = sum(selected)
        rules = {"covariance": selected,
                 "probability": topk_weights(gate["chosen_logp"].tolist(), k),
                 "advantage": topk_weights(gate["advantage"].tolist(), k)}
        batch = batches[m].copy()
        for i, (seq, pos) in enumerate(coords):
            r = batch.pop((seq, pos), None)
            if r is None:  # the diagnostic excludes EOS targets when writing JSON
                continue
            if (r["token_id"] != int(inputs["completion_ids"][seq,pos]) or
                    r["selected"] != selected[i] or
                    any(r[key] != gate[key][i].item() for key in ("advantage","covariance","chosen_logp"))):
                raise ValueError(f"Summary and saved batch differ: {file}, {seq}, {pos}")
            if r["advantage"] > 0:
                for rule, weights in rules.items():
                    totals[rule][0] += weights[i]
                    totals[rule][1] += weights[i] * r["drop_off"]
        if batch:
            raise ValueError(f"Unmatched summary positions: {file}")
    return data["start_step"], totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summaries", type=Path, nargs="+")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    results = {}
    for path in args.summaries:
        step, counts = analyze(path)
        if step in results:
            raise ValueError(f"Duplicate checkpoint {step}")
        results[step] = counts
    with args.output.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step","rule","expected_eligible_positions","inclusion_weighted_mean_D_OFF_nats"])
        for step, counts in sorted(results.items()):
            for rule, (n, total) in counts.items():
                w.writerow([step, rule, n, total/n if n else "NA"])


if __name__ == "__main__":
    main()
