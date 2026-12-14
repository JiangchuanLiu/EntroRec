"""CPU-only R1C6 token-position composition from paired entropy diagnostics."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from calc_exposure_revised import clean_title

GROUPS = ("all", "selected", "gated")


def count_positions(records, decode, catalog, heads):
    sequences = defaultdict(list)
    for row in records:
        sequences[row["microbatch"], row["sequence"]].append(row)
    if not sequences:
        raise ValueError("Empty token_records")
    counts = {group: Counter() for group in GROUPS}
    for key, seq in sequences.items():
        seq.sort(key=lambda r: r["position"])
        if [r["position"] for r in seq] != list(range(len(seq))):
            raise ValueError(f"Incomplete or duplicated completion at {key}")
        title = clean_title(decode([r["token_id"] for r in seq]))
        category = "head" if title in heads else "tail" if title in catalog else "unmatched"
        for row in seq:
            selected, gated = row["selected"], row["effective_gated"]
            if type(selected) is not bool or type(gated) is not bool or (gated and not selected):
                raise ValueError(f"Invalid selection record at {key}")
            counts["all"][category] += 1
            if selected:
                counts["selected"][category] += 1
            if gated:
                counts["gated"][category] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--catalog", type=Path, default=Path("data/Amazon/info/Industrial_and_Scientific_5_1996-10-2018-11.txt"))
    parser.add_argument("--heads", type=Path, default=Path("data/Amazon/train/Industrial_and_Scientific_head_titles.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    catalog = {clean_title(line.rsplit("\t", 1)[0]) for line in args.catalog.read_text(encoding="utf-8").splitlines() if line.strip()}
    heads = {clean_title(t) for t in json.loads(args.heads.read_text(encoding="utf-8"))}
    if not heads or not heads <= catalog:
        raise ValueError("Head titles do not match the catalog")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    results = []
    steps = set()
    pooled = {group: Counter() for group in GROUPS}
    for path in args.inputs:
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("branch") != "on" and not ("control_validation" in d and "branch" not in d):
            raise ValueError(f"Expected ON result or paired summary: {path}")
        step = d["start_step"]
        if step in steps:
            raise ValueError(f"Duplicate checkpoint step {step}; pass one input per stage")
        steps.add(step)
        counts = count_positions(d["token_records"], lambda ids: tokenizer.decode(ids, skip_special_tokens=True), catalog, heads)
        for group in GROUPS:
            pooled[group].update(counts[group])
        results.append((step, str(path), counts))
    with args.output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step","source","group","positions","head","tail","unmatched","head_pct_matched","tail_pct_matched"])
        for step, source, counts in sorted(results) + [("pooled","",pooled)]:
            for group in GROUPS:
                c = counts[group]
                n = c["head"] + c["tail"]
                writer.writerow([step,source,group,sum(c.values()),c["head"],c["tail"],c["unmatched"],
                                 round(100*c["head"]/n,4) if n else "", round(100*c["tail"]/n,4) if n else ""])
    print(f"Wrote {len(steps)} checkpoints and pooled counts to {args.output}")


if __name__ == "__main__":
    main()
