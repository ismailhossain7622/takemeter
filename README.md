# TakeMeter — r/nba Discourse Quality Classifier

A fine-tuned DistilBERT classifier that labels r/nba posts and comments by **reasoning
posture**: `analysis`, `hot_take`, or `reaction`. Compared head-to-head against a
zero-shot Groq (`llama-3.3-70b-versatile`) baseline.

> Design notes and decision rules live in [planning.md](planning.md). This README is the
> standalone final report.

---

## 1. Community choice & reasoning

**r/nba.** NBA discourse is uniquely *varied in quality within a single thread* — a sharp
tactical breakdown, a confident-but-unsupported declaration, and pure emotional venting
often appear seconds apart on the same play. That natural variance is what a
discourse-quality classifier needs. The community also already evaluates takes in these
terms ("that's a hot take," "actual analysis"), so the distinctions are native to how
participants talk. Public text is abundant via Reddit's public endpoints.

## 2. Label taxonomy

The model measures *how* a take reasons, not whether the opinion is correct.

| Label | Definition | Example 1 | Example 2 |
|---|---|---|---|
| **analysis** | Structured claim backed by specific, verifiable evidence (stats, film, history); reasoning stands without the opinion framing. | "Jokic's passing out of the short roll forces the weak-side defender to commit — that's where Gordon's backdoor cuts come from. It's a read." | "Boston's D-rating was top-3 before the break, 14th after — almost entirely on interior FG% allowed once they switched everything." |
| **hot_take** | Bold opinion asserted *without* genuine evidence; declares rather than argues. | "LeBron is the most overrated playoff performer of all time and it's not close." | "Wemby is already a top-5 player in the league. Easily." |
| **reaction** | Immediate emotional response to a moment; expresses a feeling, not a claim. | "BRO WHAT WAS THAT BUZZER BEATER I'm shaking" | "we are SO back lmaooo i can't breathe" |

**Boundary rule (the hard one):** strip the emotion and rhetoric. If a *supported* claim
remains → `analysis`; if an *unsupported* claim remains → `hot_take`; if nothing remains →
`reaction`. A single stat bolted onto a verdict for effect is `hot_take`, not `analysis`.

## 3. Data: source, process, distribution

- **Source:** r/nba via Reddit's public JSON / OAuth endpoints (public content only),
  pulling submission text and comment trees from hot/top and game threads to maximize
  quality variance. Collector: [scripts/collect_reddit.py](scripts/collect_reddit.py).
- **Labeling process:** every row read and labeled by hand against the planning.md
  definitions. Optional Groq pre-labeling produced a *starting guess* per row
  (`prelabel` column); **every guess was reviewed and corrected** — see AI Usage.
- **Final dataset:** `data/labeled.csv` (single file; the pipeline splits 70/15/15).

**Label distribution:** `FILL AFTER LABELING` — run
`python scripts/dataset_stats.py data/labeled.csv` and paste the counts here. Target: no
class >70%, each ≥20%.

| label | count | % |
|---|---|---|
| analysis | _ | _ |
| hot_take | _ | _ |
| reaction | _ | _ |

### Three genuinely difficult examples (and what I decided)
*(Fill from your annotation notes — see planning.md §3 for the decision rules.)*
1. **`FILL`** — between `analysis`/`hot_take`. Decision: …
2. **`FILL`** — between `hot_take`/`reaction`. Decision: …
3. **`FILL`** — … Decision: …

## 4. Fine-tuning approach

- **Base model:** `distilbert-base-uncased` (HuggingFace).
- **Setup:** sequence classification head, 3 classes, max_len 256, stratified 70/15/15
  split (seed 42), best checkpoint chosen by validation **macro-F1**.
- **Hyperparameter decision:** I run **4 epochs** rather than the default 3. With only
  ~200 examples the model is still improving at epoch 3 on validation macro-F1, and
  `load_best_model_at_end` guards against overfitting if epoch 4 regresses. LR `2e-5` and
  batch `16` are standard for DistilBERT fine-tuning and were left at defaults.
  *(If your run shows epoch-3 best, note that here instead — report what actually happened.)*

## 5. Baseline

Zero-shot **Groq `llama-3.3-70b-versatile`** classifies the same locked test set with no
task-specific training. The prompt embeds the three definitions + the boundary rule and
instructs the model to output only the label word; unparsable outputs are flagged. Prompt
in [scripts/labels_config.py](scripts/labels_config.py) (`build_prompt`), runner in
[scripts/baseline_groq.py](scripts/baseline_groq.py) / Notebook Section 5.

## 6. Evaluation report

> Numbers below are `FILL AFTER RUNNING`. Source of truth: `outputs/evaluation_results.json`
> (produced by `scripts/compare.py` / Notebook Section 6). Confusion matrix image:
> `outputs/confusion_matrix.png`.

### Overall + per-class

| metric | Baseline (Groq) | Fine-tuned (DistilBERT) |
|---|---|---|
| accuracy | _ | _ |
| macro-F1 | _ | _ |
| F1 analysis | _ | _ |
| F1 hot_take | _ | _ |
| F1 reaction | _ | _ |

### Confusion matrix (fine-tuned)

![confusion matrix](outputs/confusion_matrix.png)

|  | pred analysis | pred hot_take | pred reaction |
|---|---|---|---|
| **true analysis** | _ | _ | _ |
| **true hot_take** | _ | _ | _ |
| **true reaction** | _ | _ | _ |

### Three wrong predictions, analyzed
*(Pull from `evaluation_results.json` → `finetuned_wrong_predictions`. For each: which
boundary failed, why it's hard, labeling-vs-data problem, what would fix it.)*
1. **true=`_` pred=`_`** — "…". Analysis: …
2. **true=`_` pred=`_`** — "…". Analysis: …
3. **true=`_` pred=`_`** — "…". Analysis: …

### Sample classifications (fine-tuned)
*(3–5 posts run through the model; ≥1 correct example explained.)*

| post | predicted | confidence | note |
|---|---|---|---|
| "…" | _ | _ | ✅ correct — reasonable because … |
| "…" | _ | _ |  |
| "…" | _ | _ |  |

## 7. Reflection: learned vs. intended

*(Higher-level than the wrong-prediction list. Did the model learn the
reasoning-posture distinction I intended, or a surface proxy — e.g. emoji/length for
`reaction`, hedging words for `analysis`? What did it overfit to? What did it miss?)*
`FILL AFTER RUNNING`

## 8. Spec reflection

- **One way the spec helped:** forcing the boundary decision rules in planning.md §3
  *before* annotating kept my labels consistent across 200 examples — without it the
  `analysis`/`hot_take` line would have drifted. `FILL with a concrete instance.`
- **One way implementation diverged:** `FILL` — e.g. "I planned thirds per class but
  `analysis` was scarce, so I did a targeted second collection pass / downsampled
  `reaction`," and why.

## 9. AI usage

1. **Label stress-testing (Groq).** I directed Groq to generate 10 boundary-case r/nba
   posts ([scripts/stress_test_labels.py](scripts/stress_test_labels.py)). It produced
   `FILL`; I couldn't cleanly classify `FILL`, so I tightened the §3 rule on `FILL`.
2. **Annotation pre-labeling (Groq).** I directed Groq to assign a starting-guess label
   per raw row ([scripts/prelabel.py](scripts/prelabel.py)). I reviewed every guess and
   overrode `FILL` of them (e.g. it called stat-bolted hot takes `analysis`).
3. **Failure-pattern analysis.** I pasted the misclassified test examples into an LLM and
   asked for systematic patterns; it suggested `FILL`. I verified by re-reading and
   discarded/kept `FILL`.

*(Disclosure: Groq was used for pre-labeling per #2; all final labels are human-reviewed.)*

---

## How to run

```bash
pip install -r requirements.txt

# 1. Collect raw candidates (run on a non-blocked network; OAuth fallback below)
python scripts/collect_reddit.py --target 260
#    If you get HTTP 403, create a free Reddit "script" app at
#    https://www.reddit.com/prefs/apps and use OAuth:
python scripts/collect_reddit.py --target 260 --oauth \
       --client-id YOUR_ID --client-secret YOUR_SECRET

# 2. (optional) Pre-label with Groq, then REVIEW every row by hand
export GROQ_API_KEY=...
python scripts/prelabel.py
#    -> open data/raw_candidates.csv, set the final `label` column, save as data/labeled.csv

# 3. Baseline (zero-shot Groq) on the locked test split
python scripts/baseline_groq.py --data data/labeled.csv

# 4. Fine-tune + evaluate (use Colab T4 for speed; notebook/takemeter.ipynb)
python scripts/train.py --data data/labeled.csv --epochs 4

# 5. Compare + write evaluation_results.json
python scripts/compare.py

# 6. (stretch) Interface
python interface/app.py            # Gradio UI
python interface/predict.py "LeBron is washed and it's not close"   # CLI
```

**Colab path (recommended for training):** open
[notebook/takemeter.ipynb](notebook/takemeter.ipynb), set runtime to T4 GPU, add
`GROQ_API_KEY` to Secrets, run Sections 0→2→5→3→4→6, then download
`evaluation_results.json` and `confusion_matrix.png` into `outputs/`.

## Demo video
`FILL` — link to your 3–5 min walkthrough.

## Repo layout
```
planning.md                 design doc + decision rules
data/                       sample_examples.csv (template), labeled.csv (yours)
scripts/                    collector, helpers, train, baseline, compare
notebook/takemeter.ipynb    self-contained Colab notebook
interface/                  Gradio app + CLI (stretch)
outputs/                    evaluation_results.json, confusion_matrix.png
```
