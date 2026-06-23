#!/usr/bin/env python3
"""Print label distribution + imbalance check for a labeled CSV.
    python scripts/dataset_stats.py data/labeled.csv
"""
import sys
from collections import Counter

from data_utils import load_csv
from labels_config import LABELS


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/labeled.csv"
    _, labels = load_csv(path)
    n = len(labels)
    dist = Counter(labels)
    print(f"\nTotal labeled: {n}\n")
    print(f"{'label':10s} {'count':>6s} {'%':>7s}")
    for l in LABELS:
        c = dist.get(l, 0)
        print(f"{l:10s} {c:>6d} {c/n*100:>6.1f}%")
    top = max(dist.values()) / n
    low = min(dist.get(l, 0) for l in LABELS) / n
    print()
    if top > 0.70:
        print(f"⚠️  Majority class is {top*100:.0f}% (>70%). Collect more minority examples.")
    elif low < 0.20:
        print(f"⚠️  Smallest class is {low*100:.0f}% (<20%). Consider rebalancing.")
    else:
        print("✅ Distribution within bounds (no class >70%, each ≥20%).")

    # Markdown table to paste into the README
    print("\n--- README table ---")
    print("| label | count | % |\n|---|---|---|")
    for l in LABELS:
        c = dist.get(l, 0)
        print(f"| {l} | {c} | {c/n*100:.1f}% |")


if __name__ == "__main__":
    main()
