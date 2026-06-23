"""Generates notebook/takemeter.ipynb (valid JSON via json.dump). Run once:
    python scripts/_build_notebook.py
"""
import json
import os

def md(*lines):
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines]}

def code(*lines):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": [l + "\n" for l in lines]}

cells = []

cells.append(md(
    "# TakeMeter — r/nba Discourse Classifier",
    "Fine-tune DistilBERT to label posts as **analysis / hot_take / reaction**, "
    "compared against a zero-shot Groq baseline.",
    "",
    "**Before running:** Runtime → Change runtime type → **T4 GPU**. "
    "Add `GROQ_API_KEY` via the 🔑 Secrets panel.",
))

# --- Section 0: install ---
cells.append(md("## Section 0 — Setup"))
cells.append(code(
    "!pip -q install transformers datasets scikit-learn groq matplotlib",
))

# --- Section 1: labels + upload ---
cells.append(md(
    "## Section 1 — Labels & Upload your CSV",
    "Upload your single labeled CSV (columns include `text` and `label`)."))
cells.append(code(
    "LABELS = ['analysis', 'hot_take', 'reaction']",
    "LABEL2ID = {l: i for i, l in enumerate(LABELS)}",
    "ID2LABEL = {i: l for i, l in enumerate(LABELS)}",
    "",
    "DEFINITIONS = {",
    "    'analysis': 'A structured claim supported by specific, verifiable evidence "
    "(stats, tactical/film observation, historical comparison). Reasoning stands without the opinion framing.',",
    "    'hot_take': 'A bold, confident opinion asserted WITHOUT genuine evidence. Declares rather than argues; "
    "any evidence is vague, cherry-picked, or decorative.',",
    "    'reaction': 'An immediate emotional response to a moment. Little to no argument; expresses a feeling, not a claim.',",
    "}",
))
cells.append(code(
    "from google.colab import files",
    "import pandas as pd, io",
    "up = files.upload()",
    "fname = list(up.keys())[0]",
    "df = pd.read_csv(io.BytesIO(up[fname]))",
    "df['label'] = df['label'].astype(str).str.strip().str.lower().str.replace(' ', '_')",
    "df = df[df['label'].isin(LABELS) & df['text'].notna()].reset_index(drop=True)",
    "print('Loaded', len(df), 'labeled rows')",
    "print(df['label'].value_counts())",
))

# --- Section 2: split + tokenize ---
cells.append(md(
    "## Section 2 — Split (70/15/15) & Tokenize",
    "Deterministic stratified split (seed=42) so the baseline and fine-tuned model "
    "share the SAME test set."))
cells.append(code(
    "from sklearn.model_selection import train_test_split",
    "X = df['text'].tolist(); y = df['label'].tolist()",
    "X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)",
    "X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.15/0.85, random_state=42, stratify=y_tmp)",
    "for n, ys in [('train', y_train), ('val', y_val), ('test', y_test)]:",
    "    from collections import Counter; print(n, len(ys), dict(Counter(ys)))",
))
cells.append(code(
    "from transformers import AutoTokenizer",
    "from datasets import Dataset",
    "BASE_MODEL = 'distilbert-base-uncased'",
    "tok = AutoTokenizer.from_pretrained(BASE_MODEL)",
    "def make(X, y):",
    "    return Dataset.from_dict({'text': X, 'label': [LABEL2ID[l] for l in y]})",
    "def tokenize(b):",
    "    return tok(b['text'], truncation=True, padding='max_length', max_length=256)",
    "ds = {k: make(X, y).map(tokenize, batched=True) for k, (X, y) in "
    "{'train': (X_train, y_train), 'val': (X_val, y_val), 'test': (X_test, y_test)}.items()}",
))

# --- Section 5 (run before training, as project says) : baseline ---
cells.append(md(
    "## Section 5 — Zero-shot Groq baseline (run BEFORE fine-tuning)",
    "Classifies the test set with no training. This is what fine-tuning must beat."))
cells.append(code(
    "from google.colab import userdata",
    "import os",
    "os.environ['GROQ_API_KEY'] = userdata.get('GROQ_API_KEY')",
    "from groq import Groq",
    "client = Groq()",
    "GROQ_MODEL = 'llama-3.3-70b-versatile'",
))
cells.append(code(
    "def build_prompt(text):",
    "    defs = '\\n'.join(f'- {l}: {DEFINITIONS[l]}' for l in LABELS)",
    "    return (f'You are classifying the discourse quality of one r/nba post.\\n'",
    "            f'Respond with ONLY one label word:\\n\\n{defs}\\n\\n'",
    "            f'Rule: strip the emotion; supported claim -> analysis; unsupported claim -> hot_take; "
    "nothing left -> reaction. A single stat bolted onto a verdict is hot_take.\\n\\n'",
    "            f'Post:\\n\"\"\"{text}\"\"\"\\n\\nLabel:')",
    "",
    "def normalize(r):",
    "    r = r.strip().lower().replace(' ', '_').replace('-', '_')",
    "    for l in LABELS:",
    "        if l in r: return l",
    "    return None",
))
cells.append(code(
    "import time",
    "base_pred = []; unparsed = 0",
    "for i, t in enumerate(X_test):",
    "    resp = client.chat.completions.create(model=GROQ_MODEL, temperature=0,",
    "        messages=[{'role':'system','content':'Answer with exactly one allowed label word, nothing else.'},",
    "                  {'role':'user','content':build_prompt(t)}])",
    "    p = normalize(resp.choices[0].message.content)",
    "    if p is None: unparsed += 1; p = LABELS[0]",
    "    base_pred.append(p)",
    "    time.sleep(0.2)",
    "print('unparsed:', unparsed)",
))
cells.append(code(
    "from sklearn.metrics import accuracy_score, classification_report",
    "base_acc = accuracy_score(y_test, base_pred)",
    "print('BASELINE accuracy:', round(base_acc, 3))",
    "print(classification_report(y_test, base_pred, labels=LABELS, zero_division=0))",
))

# --- Section 3: fine-tune ---
cells.append(md(
    "## Section 3 — Fine-tune DistilBERT",
    "Default: 4 epochs, lr 2e-5, batch 16. ~5-15 min on T4."))
cells.append(code(
    "import numpy as np",
    "from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer",
    "from sklearn.metrics import f1_score",
    "model = AutoModelForSequenceClassification.from_pretrained(",
    "    BASE_MODEL, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)",
    "def metrics(ep):",
    "    logits, y = ep; pred = np.argmax(logits, -1)",
    "    return {'accuracy': accuracy_score(y, pred), 'macro_f1': f1_score(y, pred, average='macro')}",
    "args = TrainingArguments(output_dir='out', num_train_epochs=4, learning_rate=2e-5,",
    "    per_device_train_batch_size=16, per_device_eval_batch_size=16,",
    "    eval_strategy='epoch', save_strategy='epoch', load_best_model_at_end=True,",
    "    metric_for_best_model='macro_f1', logging_steps=10, report_to='none')",
    "trainer = Trainer(model=model, args=args, train_dataset=ds['train'],",
    "    eval_dataset=ds['val'], compute_metrics=metrics)",
    "trainer.train()",
))

# --- Section 4: evaluate fine-tuned ---
cells.append(md("## Section 4 — Evaluate fine-tuned model + confusion matrix"))
cells.append(code(
    "import torch",
    "pred_out = trainer.predict(ds['test'])",
    "probs = torch.softmax(torch.tensor(pred_out.predictions), -1).numpy()",
    "ft_pred = [ID2LABEL[i] for i in probs.argmax(-1)]",
    "ft_conf = probs.max(-1)",
    "ft_acc = accuracy_score(y_test, ft_pred)",
    "print('FINE-TUNED accuracy:', round(ft_acc, 3))",
    "print(classification_report(y_test, ft_pred, labels=LABELS, zero_division=0))",
))
cells.append(code(
    "from sklearn.metrics import confusion_matrix",
    "import matplotlib.pyplot as plt",
    "cm = confusion_matrix(y_test, ft_pred, labels=LABELS)",
    "fig, ax = plt.subplots(figsize=(5,4)); im = ax.imshow(cm, cmap='Blues')",
    "ax.set_xticks(range(len(LABELS)), LABELS, rotation=45, ha='right')",
    "ax.set_yticks(range(len(LABELS)), LABELS)",
    "ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title('Confusion Matrix')",
    "for i in range(len(LABELS)):",
    "    for j in range(len(LABELS)):",
    "        ax.text(j, i, cm[i,j], ha='center', va='center', color='white' if cm[i,j]>cm.max()/2 else 'black')",
    "fig.colorbar(im); fig.tight_layout(); fig.savefig('confusion_matrix.png', dpi=120); plt.show()",
))
cells.append(code(
    "# Wrong predictions — pick 3 to analyze for your README",
    "for t, yt, yp, c in zip(X_test, y_test, ft_pred, ft_conf):",
    "    if yt != yp:",
    "        print(f'true={yt:9s} pred={yp:9s} conf={c:.2f}  {t[:90]!r}')",
))

# --- Section 6: compare + export ---
cells.append(md("## Section 6 — Compare & export evaluation_results.json"))
cells.append(code(
    "import json",
    "br = classification_report(y_test, base_pred, labels=LABELS, output_dict=True, zero_division=0)",
    "fr = classification_report(y_test, ft_pred, labels=LABELS, output_dict=True, zero_division=0)",
    "print(f\"{'metric':12s}{'baseline':>10s}{'finetuned':>11s}\")",
    "print(f\"{'accuracy':12s}{base_acc:>10.3f}{ft_acc:>11.3f}\")",
    "print(f\"{'macro_f1':12s}{br['macro avg']['f1-score']:>10.3f}{fr['macro avg']['f1-score']:>11.3f}\")",
    "for l in LABELS:",
    "    print(f\"{'F1 '+l:12s}{br[l]['f1-score']:>10.3f}{fr[l]['f1-score']:>11.3f}\")",
))
cells.append(code(
    "out = {",
    "  'baseline': {'model':'llama-3.3-70b-versatile','accuracy':base_acc,'report':br,",
    "      'confusion_matrix':confusion_matrix(y_test, base_pred, labels=LABELS).tolist()},",
    "  'finetuned': {'model':BASE_MODEL,'accuracy':ft_acc,'report':fr,",
    "      'confusion_matrix':cm.tolist(),'hyperparams':{'epochs':4,'lr':2e-5,'batch':16}},",
    "  'labels':LABELS,",
    "  'wrong':[{'text':t,'true':yt,'pred':yp,'confidence':float(c)}",
    "           for t,yt,yp,c in zip(X_test,y_test,ft_pred,ft_conf) if yt!=yp],",
    "}",
    "json.dump(out, open('evaluation_results.json','w'), indent=2)",
    "from google.colab import files",
    "files.download('evaluation_results.json'); files.download('confusion_matrix.png')",
    "# Save the model too if you want the interface to use it:",
    "trainer.save_model('takemeter_model'); tok.save_pretrained('takemeter_model')",
))

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"},
                   "accelerator": "GPU", "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 0}

os.makedirs("notebook", exist_ok=True)
with open("notebook/takemeter.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("Wrote notebook/takemeter.ipynb with", len(cells), "cells")
