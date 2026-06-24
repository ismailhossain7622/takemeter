#!/usr/bin/env python3
"""Stretch-feature analyses, computed from the existing output JSON files:

  1. Confidence calibration  - do higher-confidence predictions get it right more often?
  2. Error-pattern analysis  - the dominant systematic error direction, with counts.
  3. Inter-annotator agreement - Cohen's kappa + % agreement between my labels and an
     independent second labeling (default: the zero-shot Groq labels from the baseline run;
     or pass --human_csv with a 'label' column from a second human annotator).

Usage:
    python scripts/stretch_analysis.py
    python scripts/stretch_analysis.py --human_csv data/annotator2.csv
"""
import argparse
import json
import os
from collections import Counter


def load(p):
    with open(p) as f:
        return json.load(f)


def calibration(ft):
    conf = ft["confidence"]
    correct = [yt == yp for yt, yp in zip(ft["y_true"], ft["y_pred"])]
    bins = [(0.0, 0.5, "low  (<50%)"), (0.5, 0.6, "med  (50-60%)"),
            (0.6, 1.01, "high (>60%)")]
    print("\n=== 1. CONFIDENCE CALIBRATION (fine-tuned, test set) ===")
    print(f"{'bin':16s} {'n':>3s} {'accuracy':>9s} {'avg_conf':>9s}")
    rows = []
    for lo, hi, name in bins:
        idx = [i for i, c in enumerate(conf) if lo <= c < hi]
        if not idx:
            print(f"{name:16s} {0:>3d} {'-':>9s} {'-':>9s}"); continue
        acc = sum(correct[i] for i in idx) / len(idx)
        avgc = sum(conf[i] for i in idx) / len(idx)
        print(f"{name:16s} {len(idx):>3d} {acc:>9.2f} {avgc:>9.2f}")
        rows.append((name, len(idx), round(acc, 2), round(avgc, 2)))
    monotonic = all(rows[i][2] <= rows[i + 1][2] for i in range(len(rows) - 1))
    print(f"-> higher-confidence bins more accurate? {'YES' if monotonic else 'NOT cleanly'}")
    return rows, monotonic


def error_patterns(ft):
    labels = ft["labels"]
    wrong = [(yt, yp) for yt, yp in zip(ft["y_true"], ft["y_pred"]) if yt != yp]
    total = len(ft["y_true"])
    print("\n=== 2. ERROR-PATTERN ANALYSIS (fine-tuned, test set) ===")
    print(f"{len(wrong)}/{total} wrong. Error directions (true -> pred):")
    c = Counter(f"{yt} -> {yp}" for yt, yp in wrong)
    for k, v in c.most_common():
        print(f"  {k:24s} {v}")
    top, n = c.most_common(1)[0]
    print(f"-> dominant pattern: {top}  ({n}/{len(wrong)} = "
          f"{n/len(wrong)*100:.0f}% of all errors)")
    return c


def agreement(my_labels, other_labels, source):
    from sklearn.metrics import cohen_kappa_score
    assert len(my_labels) == len(other_labels)
    n = len(my_labels)
    agree = sum(a == b for a, b in zip(my_labels, other_labels))
    kappa = cohen_kappa_score(my_labels, other_labels)
    print(f"\n=== 3. INTER-ANNOTATOR RELIABILITY (n={n}; 2nd annotator = {source}) ===")
    print(f"  raw agreement : {agree}/{n} = {agree/n*100:.1f}%")
    print(f"  Cohen's kappa : {kappa:.3f}  "
          f"({'fair' if kappa<0.4 else 'moderate' if kappa<0.6 else 'substantial'})")
    print("  disagreements (mine -> theirs):")
    dis = Counter(f"{a} / {b}" for a, b in zip(my_labels, other_labels) if a != b)
    for k, v in dis.most_common():
        print(f"    {k:24s} {v}")
    return {"n": n, "agreement_pct": round(agree / n * 100, 1),
            "kappa": round(kappa, 3), "disagreements": dict(dis), "source": source}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", default="outputs/finetuned_results.json")
    ap.add_argument("--baseline", default="outputs/baseline_results.json")
    ap.add_argument("--human_csv", default=None,
                    help="CSV with a 'label' column from a 2nd human annotator (same "
                         "order/rows as the test set) to use instead of the LLM labels.")
    ap.add_argument("--out", default="outputs/stretch_analysis.json")
    args = ap.parse_args()

    ft = load(args.ft)
    base = load(args.baseline)

    cal_rows, monotonic = calibration(ft)
    err = error_patterns(ft)

    # Inter-annotator: my labels (ground truth I assigned) vs independent 2nd labeling.
    my_labels = base["y_true"]
    if args.human_csv and os.path.exists(args.human_csv):
        import csv
        other = [r["label"].strip().lower() for r in csv.DictReader(open(args.human_csv))]
        src = "human annotator #2"
    else:
        other = base["y_pred"]          # Groq zero-shot, labeled blind to my labels
        src = "LLM (Groq zero-shot, disclosed)"
    agr = agreement(my_labels, other, src)

    with open(args.out, "w") as f:
        json.dump({"calibration": cal_rows, "calibration_monotonic": monotonic,
                   "error_directions": dict(err), "inter_annotator": agr}, f, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
