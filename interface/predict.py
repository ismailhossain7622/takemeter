"""Shared inference: load the fine-tuned model from model/ and classify text.

Used by both the CLI (this file, run directly) and the Gradio app (app.py).
"""
import sys
from functools import lru_cache

DEFAULT_MODEL_DIR = "model"


@lru_cache(maxsize=1)
def _load(model_dir):
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    return tok, model, torch


def classify(text, model_dir=DEFAULT_MODEL_DIR):
    """Return (label, confidence, {label: prob}) for one post."""
    tok, model, torch = _load(model_dir)
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    idx = int(probs.argmax())
    label = model.config.id2label[idx]
    dist = {model.config.id2label[i]: round(float(p), 4)
            for i, p in enumerate(probs)}
    return label, round(float(probs[idx]), 4), dist


if __name__ == "__main__":
    md = DEFAULT_MODEL_DIR
    if len(sys.argv) > 1 and sys.argv[1] == "--model":
        md = sys.argv[2]
        text = " ".join(sys.argv[3:])
    else:
        text = " ".join(sys.argv[1:])
    if not text:
        text = input("Enter an r/nba post: ")
    label, conf, dist = classify(text, md)
    print(f"\nLabel:      {label}")
    print(f"Confidence: {conf:.1%}")
    print("All probs:  " + "  ".join(f"{k}={v:.2f}" for k, v in dist.items()))
