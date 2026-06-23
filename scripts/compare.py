#!/usr/bin/env python3
"""Milestone 5/6 — side-by-side baseline vs fine-tuned, and write evaluation_results.json.

Also dumps the fine-tuned model's wrong predictions (with confidence) so you can pick 3 to
analyze for the README, and feed them to an LLM for pattern-finding (AI Tool Plan c).

Usage:
    python scripts/compare.py
"""
import argparse
import json
import os


def load(path):
    if not os.path.exists(path):
        raise SystemExit(f"Missing {path} — run the step that produces it first.")
    with open(path) as f:
        return json.load(f)


def f1s(report, labels):
    return {l: round(report.get(l, {}).get("f1-score", 0.0), 3) for l in labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="outputs/baseline_results.json")
    ap.add_argument("--finetuned", default="outputs/finetuned_results.json")
    ap.add_argument("--out", default="outputs/evaluation_results.json")
    args = ap.parse_args()

    base = load(args.baseline)
    ft = load(args.finetuned)
    labels = ft["labels"]

    def macro(r):
        return round(r.get("macro avg", {}).get("f1-score", 0.0), 3)

    print("\n=== Baseline vs Fine-tuned (test set) ===")
    print(f"{'metric':22s} {'baseline':>10s} {'finetuned':>10s}")
    print(f"{'accuracy':22s} {base['accuracy']:>10.3f} {ft['accuracy']:>10.3f}")
    print(f"{'macro F1':22s} {macro(base['report']):>10.3f} {macro(ft['report']):>10.3f}")
    for l in labels:
        bf = f1s(base["report"], labels)[l]
        ff = f1s(ft["report"], labels)[l]
        print(f"{'F1 ['+l+']':22s} {bf:>10.3f} {ff:>10.3f}")

    # Wrong predictions of the fine-tuned model
    wrong = []
    conf = ft.get("confidence", [None] * len(ft["y_true"]))
    for txt, yt, yp, c in zip(ft["test_texts"], ft["y_true"], ft["y_pred"], conf):
        if yt != yp:
            wrong.append({"text": txt, "true": yt, "pred": yp,
                          "confidence": round(c, 3) if c is not None else None})

    print(f"\nFine-tuned got {len(wrong)} / {len(ft['y_true'])} test examples wrong.")
    print("Wrong predictions (pick 3 to analyze for the README):")
    for w in wrong:
        c = f" conf={w['confidence']}" if w["confidence"] is not None else ""
        print(f"  true={w['true']:9s} pred={w['pred']:9s}{c}  {w['text'][:90]!r}")

    out = {
        "comparison": {
            "baseline": {"model": base["model"], "accuracy": base["accuracy"],
                          "macro_f1": macro(base["report"]),
                          "per_class_f1": f1s(base["report"], labels)},
            "finetuned": {"model": ft["model"], "accuracy": ft["accuracy"],
                           "macro_f1": macro(ft["report"]),
                           "per_class_f1": f1s(ft["report"], labels),
                           "hyperparams": ft.get("hyperparams")},
        },
        "labels": labels,
        "finetuned_confusion_matrix": ft["confusion_matrix"],
        "baseline_confusion_matrix": base["confusion_matrix"],
        "finetuned_wrong_predictions": wrong,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {args.out} (commit this to the repo).")


if __name__ == "__main__":
    main()
