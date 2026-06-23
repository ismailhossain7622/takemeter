#!/usr/bin/env python3
"""AI Tool Plan (a): label stress-testing.

Ask Groq to generate posts that sit ON THE BOUNDARY between two labels. If you can't
classify its output cleanly, your definitions need tightening BEFORE you annotate 200.

Usage:
    export GROQ_API_KEY=...        # or pass --key
    python scripts/stress_test_labels.py
"""
import argparse
import os
import sys

from labels_config import DEFINITIONS, LABELS

MODEL = "llama-3.3-70b-versatile"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=os.environ.get("GROQ_API_KEY"))
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()
    if not args.key:
        sys.exit("Set GROQ_API_KEY or pass --key")

    try:
        from groq import Groq
    except ImportError:
        sys.exit("pip install groq")

    defs = "\n".join(f"- {l}: {DEFINITIONS[l]}" for l in LABELS)
    prompt = f"""I am building an r/nba discourse classifier with these labels:

{defs}

Generate {args.n} realistic r/nba posts that sit RIGHT ON THE BOUNDARY between two of
these labels — the hardest possible cases to classify. For each, output:
  POST: <the post text>
  TENSION: <which two labels it sits between and why>

Make them genuinely ambiguous, not obvious. Vary which boundary they test."""

    client = Groq(api_key=args.key)
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.9,
    )
    print(resp.choices[0].message.content)
    print("\n---\nReview each: can you classify it with your current rules? "
          "If not, tighten the definitions in planning.md §3 before annotating.")


if __name__ == "__main__":
    main()
