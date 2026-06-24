#!/usr/bin/env python3
"""Milestone 5 — fine-tune distilbert-base-uncased and evaluate on the test split.

Mirrors Colab Sections 3 & 4. Trains on the SAME deterministic split the baseline used,
saves the model to model/, writes outputs/finetuned_results.json and
outputs/confusion_matrix.png.

Runs on CPU (slow) or GPU/MPS (fast) automatically. On a T4 GPU ~5-15 min for 200 rows.

Usage:
    python scripts/train.py --data data/labeled.csv --epochs 4 --lr 2e-5 --batch 16
"""
import argparse
import json
import os

from data_utils import load_csv, split, summarize
from labels_config import ID2LABEL, LABEL2ID, LABELS

BASE_MODEL = "distilbert-base-uncased"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/labeled.csv")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--class_weights", action="store_true", default=True,
                    help="Weight the loss inversely to class frequency (fixes the "
                         "minority class never being predicted).")
    ap.add_argument("--no_class_weights", dest="class_weights", action="store_false")
    ap.add_argument("--maxlen", type=int, default=256)
    ap.add_argument("--model_out", default="model")
    ap.add_argument("--out", default="outputs/finetuned_results.json")
    ap.add_argument("--cm", default="outputs/confusion_matrix.png")
    args = ap.parse_args()

    import numpy as np
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              Trainer, TrainingArguments)

    texts, labels = load_csv(args.data)
    splits = split(texts, labels)
    summarize(splits)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)

    def to_ds(pair):
        x, y = pair
        return Dataset.from_dict({"text": x, "label": [LABEL2ID[l] for l in y]})

    def tokenize(batch):
        return tok(batch["text"], truncation=True, padding="max_length",
                   max_length=args.maxlen)

    ds = {k: to_ds(v).map(tokenize, batched=True) for k, v in splits.items()}

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)

    # ---- class weights (inverse frequency) to stop the minority class collapsing ----
    weights = None
    if args.class_weights:
        from collections import Counter
        counts = Counter(LABEL2ID[l] for l in splits["train"][1])
        total = sum(counts.values())
        weights = torch.tensor(
            [total / (len(LABELS) * counts.get(i, 1)) for i in range(len(LABELS))],
            dtype=torch.float)
        print("Class weights:", {ID2LABEL[i]: round(float(w), 2)
                                  for i, w in enumerate(weights)})

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            w = weights.to(outputs.logits.device) if weights is not None else None
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=w)
            return (loss, outputs) if return_outputs else loss

    from sklearn.metrics import accuracy_score, f1_score

    def metrics(eval_pred):
        logits, y = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(y, preds),
                "macro_f1": f1_score(y, preds, average="macro")}

    targs = TrainingArguments(
        output_dir="results",
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=10,
        report_to="none",
    )
    trainer = WeightedTrainer(model=model, args=targs,
                              train_dataset=ds["train"], eval_dataset=ds["val"],
                              compute_metrics=metrics)

    print("\nFine-tuning ...")
    trainer.train()

    # ---- evaluate on TEST ----
    print("\nEvaluating on test split ...")
    pred_out = trainer.predict(ds["test"])
    logits = pred_out.predictions
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    pred_ids = probs.argmax(axis=-1)
    conf = probs.max(axis=-1)
    y_true = [ID2LABEL[i] for i in pred_out.label_ids]
    y_pred = [ID2LABEL[i] for i in pred_ids]

    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix)
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=LABELS,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    print(f"\nFine-tuned accuracy: {acc:.3f}")
    print(classification_report(y_true, y_pred, labels=LABELS, zero_division=0))

    # ---- confusion matrix image ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=45, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Fine-tuned DistilBERT — Confusion Matrix")
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im); fig.tight_layout()
    os.makedirs(os.path.dirname(args.cm), exist_ok=True)
    fig.savefig(args.cm, dpi=120)
    print(f"Saved {args.cm}")

    # ---- save model + results ----
    trainer.save_model(args.model_out)
    tok.save_pretrained(args.model_out)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({
            "model": BASE_MODEL, "type": "fine-tuned",
            "hyperparams": {"epochs": args.epochs, "lr": args.lr,
                            "batch": args.batch, "max_len": args.maxlen},
            "accuracy": acc, "report": report,
            "confusion_matrix": cm.tolist(), "labels": LABELS,
            "test_texts": splits["test"][0], "y_true": y_true, "y_pred": y_pred,
            "confidence": conf.tolist(),
        }, f, indent=2)
    print(f"Wrote {args.out} and saved model to {args.model_out}/")


if __name__ == "__main__":
    main()
