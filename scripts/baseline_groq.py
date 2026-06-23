#!/usr/bin/env python3
"""Milestone 4 — zero-shot baseline with Groq llama-3.3-70b-versatile.

Classifies the TEST split (the same deterministic split the fine-tuned model uses) with
no task-specific training, and saves predictions + metrics to outputs/baseline_results.json.

Usage:
    export GROQ_API_KEY=...
    python scripts/baseline_groq.py --data data/labeled.csv
"""
import argparse
import json
import os
import sys
import time

from data_utils import load_csv, split, summarize
from labels_config import LABELS, SYSTEM_PROMPT, build_prompt

MODEL = "llama-3.3-70b-versatile"


def normalize(resp):
    r = resp.strip().lower().replace(" ", "_").replace("-", "_")
    for l in LABELS:
        if l in r:
            return l
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/labeled.csv")
    ap.add_argument("--key", default=os.environ.get("GROQ_API_KEY"))
    ap.add_argument("--out", default="outputs/baseline_results.json")
    args = ap.parse_args()
    if not args.key:
        sys.exit("Set GROQ_API_KEY or pass --key")
    try:
        from groq import Groq
    except ImportError:
        sys.exit("pip install groq")

    texts, labels = load_csv(args.data)
    splits = split(texts, labels)
    summarize(splits)
    x_test, y_test = splits["test"]
    print(f"\nRunning zero-shot baseline on {len(x_test)} test examples ...")

    client = Groq(api_key=args.key)
    preds, unparsed = [], 0
    for i, text in enumerate(x_test):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": build_prompt(text)}],
                temperature=0,
            )
            p = normalize(resp.choices[0].message.content)
        except Exception as e:
            print(f"  row {i}: {e}")
            p = None
        if p is None:
            unparsed += 1
            p = LABELS[0]  # fall back so metrics still compute; counted as unparsed
        preds.append(p)
        if i % 10 == 0:
            print(f"  {i}/{len(x_test)}")
        time.sleep(0.2)

    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, labels=LABELS,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, preds, labels=LABELS).tolist()

    print(f"\nBaseline accuracy: {acc:.3f}   (unparsable responses: {unparsed})")
    print(classification_report(y_test, preds, labels=LABELS, zero_division=0))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({
            "model": MODEL, "type": "zero-shot baseline",
            "accuracy": acc, "report": report, "confusion_matrix": cm,
            "labels": LABELS, "unparsed": unparsed,
            "test_texts": x_test, "y_true": y_test, "y_pred": preds,
        }, f, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
