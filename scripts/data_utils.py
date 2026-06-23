"""Shared dataset loading + the SINGLE canonical 70/15/15 split.

Both the Groq baseline and the fine-tuned model must evaluate on the exact same test set,
or the comparison is meaningless. Fixing seed=42 + stratify makes the split deterministic
and reproducible across both scripts and across runs."""
import csv

from labels_config import LABELS

SEED = 42


def load_csv(path):
    """Return (texts, labels) keeping only rows with a valid `label` in LABELS."""
    texts, labels, skipped = [], [], 0
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lab = (row.get("label") or "").strip().lower().replace(" ", "_")
            txt = (row.get("text") or "").strip()
            if lab in LABELS and txt:
                texts.append(txt)
                labels.append(lab)
            else:
                skipped += 1
    if skipped:
        print(f"  (skipped {skipped} rows with missing/invalid label)")
    if len(texts) < 30:
        raise SystemExit(
            f"Only {len(texts)} labeled rows found in {path}. Label your data first "
            "(fill the `label` column with one of: " + ", ".join(LABELS) + ").")
    return texts, labels


def split(texts, labels):
    """70/15/15 stratified split, deterministic. Returns dict of (texts, labels) tuples."""
    from sklearn.model_selection import train_test_split
    # First carve off test (15%), then val (15% of total = ~0.1765 of remaining).
    x_tmp, x_test, y_tmp, y_test = train_test_split(
        texts, labels, test_size=0.15, random_state=SEED, stratify=labels)
    x_train, x_val, y_train, y_val = train_test_split(
        x_tmp, y_tmp, test_size=0.15 / 0.85, random_state=SEED, stratify=y_tmp)
    return {
        "train": (x_train, y_train),
        "val": (x_val, y_val),
        "test": (x_test, y_test),
    }


def summarize(splits):
    from collections import Counter
    for name, (_, ys) in splits.items():
        dist = Counter(ys)
        print(f"  {name:5s}: {len(ys):3d}  " +
              "  ".join(f"{l}={dist.get(l,0)}" for l in LABELS))
