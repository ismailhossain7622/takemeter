#!/usr/bin/env python3
"""AI Tool Plan (b): annotation assistance / pre-labeling.

Reads data/raw_candidates.csv, asks Groq for a starting-guess label per row, and writes
the guess into the `prelabel` column with `prelabeled=true`. YOU still review and set the
final `label` column by hand for every row — the pre-label is a hint, not the answer.

Usage:
    export GROQ_API_KEY=...
    python scripts/prelabel.py --in data/raw_candidates.csv --out data/raw_candidates.csv
"""
import argparse
import csv
import os
import sys
import time

from labels_config import LABELS, SYSTEM_PROMPT, build_prompt

MODEL = "llama-3.3-70b-versatile"


def normalize(resp):
    r = resp.strip().lower().replace(" ", "_").replace("-", "_")
    for l in LABELS:
        if l in r:
            return l
    return ""  # unparseable -> leave blank, you decide


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/raw_candidates.csv")
    ap.add_argument("--out", default="data/raw_candidates.csv")
    ap.add_argument("--key", default=os.environ.get("GROQ_API_KEY"))
    ap.add_argument("--limit", type=int, default=0, help="0 = all rows")
    args = ap.parse_args()
    if not args.key:
        sys.exit("Set GROQ_API_KEY or pass --key")

    try:
        from groq import Groq
    except ImportError:
        sys.exit("pip install groq")
    client = Groq(api_key=args.key)

    with open(args.inp, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    n = len(rows) if args.limit == 0 else min(args.limit, len(rows))
    print(f"Pre-labeling {n} rows with {MODEL} ...")
    for i, row in enumerate(rows[:n]):
        if row.get("prelabeled") == "true" and row.get("prelabel"):
            continue
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": build_prompt(row["text"])}],
                temperature=0,
            )
            guess = normalize(resp.choices[0].message.content)
        except Exception as e:
            print(f"  row {i}: {e}")
            guess = ""
        row["prelabel"] = guess
        row["prelabeled"] = "true"
        if i % 20 == 0:
            print(f"  {i}/{n} ... last guess={guess!r}")
        time.sleep(0.2)

    fields = ["text", "source", "permalink", "score",
              "prelabel", "prelabeled", "notes", "label"]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})

    print(f"Wrote {args.out}. NOW REVIEW: read every row and set the final `label` "
          "column yourself. Do not trust the prelabel blindly.")


if __name__ == "__main__":
    main()
