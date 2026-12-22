#!/usr/bin/env python
"""Summary of a sweep: latency per head count, the fastest head count, and the survival probability of every head.

    python summarize.py results/head_sweep          (prints the tables and writes results/head_sweep/summary.md)

Latency: for every H, the mean decode latency and the mean end-to-end latency (prefill + decode) over the scenes, the speedup over
H = 1 (ratio of the means), and the tokens committed per round. Rows that failed the DRAM gate are left out of the latency columns.

Survival probability, from the rounds of the largest H, with the notation of the paper (Table S2): the joint-survival
probability p_k = P(a round commits at least k tokens) = P(the drafts of heads 2..k are all accepted), with p_1 = 1. The expected
tokens per round is the sum of p_k. a_k = p_k / p_(k-1) is the probability that the draft of head k is accepted given that the
drafts of heads 2..k-1 were (the conditional acceptance a_values of the Monte Carlo simulator).
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def load_rows(run_dir: Path) -> dict:
    rows_by_heads = defaultdict(list)
    for line in open(run_dir / "rows.jsonl"):
        row = json.loads(line)
        rows_by_heads[row["heads"]].append(row)
    return dict(sorted(rows_by_heads.items()))


def latency_table(rows_by_heads: dict) -> list[str]:
    summary = {}
    for heads, rows in rows_by_heads.items():
        timed = [row for row in rows if row["gate_ok"]]
        summary[heads] = {
            "scenes": len(rows),
            "decode_s": statistics.mean(row["latency"]["decode_ms"] for row in timed) / 1e3,
            "end_to_end_s": statistics.mean(row["latency"]["total_ms"] for row in timed) / 1e3,
            "tokens_per_round": sum(row["trace"]["n_tokens"] - 1 for row in rows) / sum(row["trace"]["n_rounds"] for row in rows),
            "same_tokens": sum(row["identical_to_first_H"] for row in rows),
        }
    baseline = summary[min(summary)]
    lines = ["| H | scenes | tokens/round | decode (s) | speedup | end-to-end (s) | speedup | same tokens as H=1 |",
             "|---|---|---|---|---|---|---|---|"]
    for heads, s in summary.items():
        lines.append(f"| {heads} | {s['scenes']} | {s['tokens_per_round']:.2f} | {s['decode_s']:.3f} | {baseline['decode_s'] / s['decode_s']:.2f}x | "
                     f"{s['end_to_end_s']:.3f} | {baseline['end_to_end_s'] / s['end_to_end_s']:.2f}x | {s['same_tokens']}/{s['scenes']} |")
    best_decode = min(summary, key=lambda h: summary[h]["decode_s"])
    best_end_to_end = min(summary, key=lambda h: summary[h]["end_to_end_s"])
    lines += ["", f"Fastest H: decode {best_decode}, end-to-end {best_end_to_end}."]
    return lines


def survival_table(rows_by_heads: dict) -> list[str]:
    heads = max(rows_by_heads)
    accepted = [k for row in rows_by_heads[heads] for k in row["trace"]["accepted_drafts"]]
    survival = [sum(1 for a in accepted if a >= k - 1) / len(accepted) for k in range(1, heads + 1)]
    lines = [f"Rounds of H = {heads}: {len(accepted)} (all scenes).", "",
             "| head k | p_k (joint survival) | a_k (conditional) |", "|---|---|---|"]
    for k, s in enumerate(survival, start=1):
        conditional = s / survival[k - 2] if k > 1 else 1.0
        lines.append(f"| {k} | {s:.3f} | {conditional:.3f} |")
    lines += ["", f"Sum of p_k (expected tokens per round): {sum(survival):.2f}."]
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    rows_by_heads = load_rows(run_dir)

    lines = ["# Summary", "", "## Latency per head count", ""] + latency_table(rows_by_heads)
    lines += ["", "## Survival probability per head", ""] + survival_table(rows_by_heads)
    text = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
