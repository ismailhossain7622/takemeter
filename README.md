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

**Label distribution** (207 labeled r/nba comments; no class >70%, each ≥20% ✅):

| label | count | % |
|---|---|---|
| analysis | 64 | 30.9% |
| hot_take | 51 | 24.6% |
| reaction | 92 | 44.4% |

### Three genuinely difficult examples (and what I decided)
1. *"Celtics so far are 4th in strength of schedule. Minnesota is tied for 25th."* —
   between `analysis` and `reaction`. It cites real standings, but in a power-rankings
   gripe thread it reads as a quick complaint, not a built argument. **Decision: I labeled
   it `reaction`** (context = venting about rankings) — but in hindsight this was
   inconsistent with my own §3 rule, and the model flagged it. A genuinely borderline case.
2. *"Luka actually had much better stats in the losses that series which is weird."* —
   between `analysis` and `hot_take`. References stats but gives no numbers and frames it
   casually. **Decision: `analysis`**, because it points to a specific, checkable pattern
   (per-game splits) rather than just asserting an opinion.
3. *"AC Green 1,192 will never be broken. It's the most absurd record on there."* —
   between `hot_take` and `reaction`. Emotional phrasing ("most absurd") but the core is a
   confident, unsupported claim ("will never be broken"). **Decision: `hot_take`**, per the
   §3 rule that content beats tone — strip the emotion and a bold assertion remains.

## 4. Fine-tuning approach

- **Base model:** `distilbert-base-uncased` (HuggingFace).
- **Setup:** sequence classification head, 3 classes, max_len 256, stratified 70/15/15
  split (seed 42), best checkpoint chosen by validation **macro-F1**.
- **Hyperparameter decision (the important one): class-weighted loss + 10 epochs.**
  My first run used the starter defaults (3 epochs, plain cross-entropy) and the model
  **collapsed** — it never once predicted `hot_take` and lost to the baseline (acc 0.44,
  `hot_take` F1 = 0.00; see `outputs/evaluation_results_v1_collapsed.json`). Two changes
  fixed it: (1) **inverse-frequency class weights** in the loss
  (`analysis` 1.07, `hot_take` 1.37, `reaction` 0.75) so the model is penalized for
  ignoring the minority `hot_take` class; (2) **10 epochs** instead of 3, because 144
  training rows need more passes to learn the harder `analysis`/`hot_take` boundary. LR
  was nudged `2e-5 → 3e-5`; batch left at 16. Result: `hot_take` F1 went from **0.00 →
  0.71** and the model went from losing to **beating** the baseline. The trade-off is
  lower `reaction` recall (the class is no longer over-predicted) — an acceptable exchange
  for learning all three classes. Implemented as a `WeightedTrainer` in
  [scripts/train.py](scripts/train.py).

## 5. Baseline

Zero-shot **Groq `llama-3.3-70b-versatile`** classifies the same locked test set with no
task-specific training. The prompt embeds the three definitions + the boundary rule and
instructs the model to output only the label word; unparsable outputs are flagged. Prompt
in [scripts/labels_config.py](scripts/labels_config.py) (`build_prompt`), runner in
[scripts/baseline_groq.py](scripts/baseline_groq.py) / Notebook Section 5.

## 6. Evaluation report

Both models evaluated on the **same locked 32-example test set** (deterministic
stratified split, seed 42 — `analysis`=10, `hot_take`=8, `reaction`=14). Source of truth:
[outputs/evaluation_results.json](outputs/evaluation_results.json).

> ⚠️ Note on the "66%" baseline: an earlier baseline run on the Colab notebook's *own*
> split reported 0.656. That split differs from the one the fine-tuned model trained on,
> so it isn't a fair comparison. The numbers below re-run **both** models on the identical
> seed-42 test set.

### Overall + per-class

| metric | Baseline (Groq 70B, zero-shot) | **Fine-tuned (DistilBERT)** |
|---|---|---|
| accuracy | 0.500 | **0.531** |
| macro-F1 | 0.440 | **0.548** |
| F1 analysis | 0.167 | **0.462** |
| F1 hot_take | 0.538 | **0.706** |
| F1 reaction | **0.615** | 0.476 |

The fine-tuned model wins on accuracy, macro-F1, and 2 of 3 classes. The baseline's
weakness is stark: **`analysis` recall 0.10** — the zero-shot 70B model labels almost
every reasoned claim a `hot_take` instead.

### Confusion matrix (fine-tuned)

![confusion matrix](outputs/confusion_matrix.png)

|  | pred analysis | pred hot_take | pred reaction |
|---|---|---|---|
| **true analysis** | 6 | 3 | 1 |
| **true hot_take** | 1 | 6 | 1 |
| **true reaction** | **9** | 0 | 5 |

The one large off-diagonal cell — **true `reaction` → pred `analysis` = 9** — accounts for
most errors. The model over-applies `analysis` to any post that name-drops teams,
standings, or numbers, even casual ones.

Baseline confusion matrix for contrast (it over-applies `hot_take`):

|  | pred analysis | pred hot_take | pred reaction |
|---|---|---|---|
| **true analysis** | 1 | **6** | 3 |
| **true hot_take** | 0 | 7 | 1 |
| **true reaction** | 1 | **5** | 8 |

### Three wrong predictions, analyzed
1. **true=`reaction`, pred=`analysis`** (conf 0.55) — *"Celtics so far are 4th in strength
   of schedule. Minnesota is tied for 25th."* The model saw two specific standings stats
   and called it `analysis`. **This is partly a labeling problem:** the post *does* cite
   verifiable evidence, so by my own §2 rule it's arguably `analysis`. The model is
   actually defensible here; my annotation was inconsistent (I labeled short stat-drops
   `reaction` when they're in a power-rankings thread). Fix: tighten the rule on "stat
   mentioned in passing vs. stat used as argument," and relabel similar cases.
2. **true=`analysis`, pred=`hot_take`** (conf 0.43) — *"Luka actually had much better
   stats in the losses that series which is weird."* It references stats but vaguely ("much
   better", no numbers) and with a casual, throwaway tone. The model read the *register*
   (informal, unspecific) as `hot_take`. **Model/data problem:** this is the genuinely hard
   `analysis`/`hot_take` boundary and low confidence (0.43) shows the model knew it was
   unsure. Fix: more `analysis` training examples that use loose, conversational evidence.
3. **true=`hot_take`, pred=`reaction`** (conf 0.46) — *"AC Green 1,192 will never be
   broken. It's the most absurd record on there."* A bold claim (so `hot_take`), but the
   emotional phrasing ("most absurd") tripped the model's emotion-detector toward
   `reaction`. **Model problem:** the model leans on emotional surface cues for `reaction`
   rather than on whether a claim is present. Fix: more `hot_take` examples with
   emotionally-charged wording.

### Sample classifications (fine-tuned, live from `model/`)

| post | predicted | confidence | note |
|---|---|---|---|
| "Boston's defense fell off after the break: top-3 D-rating before, 14th after, almost entirely on interior FG% allowed." | analysis | 64% | ✅ correct — cites specific, verifiable stats as the backbone of the claim, exactly the `analysis` definition. |
| "Giannis isn't top 5 is something I see wayyy too much here." | hot_take | 72% | ✅ correct — a confident ranking claim with no evidence. |
| "BRO WHAT WAS THAT BUZZER BEATER I'm literally shaking" | reaction | 56% | ✅ correct — pure in-the-moment emotion, no claim. |
| "Jokic also beats out Booker percentage wise too, going 55/47/96 for the month" | analysis | 65% | ✅ correct — slash-line evidence backing a comparison. |
| "LeBron is washed and it's not close." | reaction | 41% | ❌ wrong (should be `hot_take`). A short, bare hot take with no basketball-specific words; the low 41% confidence shows the model was unsure. |

## 7. Reflection: learned vs. intended

I intended the model to learn **reasoning posture** — whether a take is *supported*,
*asserted*, or *felt*. What it actually learned is closer to a **vocabulary detector**:

- For `analysis`, it keys on **basketball-specific nouns and numbers** (team names,
  standings, percentages). That's why it pulls casual stat-drops (true `reaction`) into
  `analysis` — the surface tokens look analytical even when no argument is being made. It
  learned "contains stats" more than "reasons from evidence."
- For `reaction`, it keys on **emotional/informal surface cues** (caps, "BRO", short
  length). When a real `hot_take` is phrased emotionally ("most absurd record"), the
  emotion cue wins and it mislabels it `reaction`.
- It learned `hot_take` best (F1 0.71) — bold ranking/verdict claims have a recognizable
  shape — but mostly by *contrast* with the other two rather than by detecting absence of
  evidence.

So the model captured the **lexical shadow** of my categories, not the **reasoning**
itself. This is the expected gap on 144 subjective examples: DistilBERT can learn "what
analysis-text looks like" far more easily than "is this claim actually supported," which
is the distinction I cared about. The zero-shot 70B baseline, interestingly, has the
*opposite* bias (it sees a claim and defaults to `hot_take`, missing real `analysis`
entirely). Neither model truly reasons about evidence; my fine-tune just happens to encode
a more balanced proxy for this specific community's text.

## 8. Spec reflection

- **One way the spec helped:** writing the boundary decision rules in planning.md §3
  *before* annotating gave me a fixed reference when labeling ambiguous posts — e.g. the
  "single stat bolted onto a verdict = `hot_take`" rule. Tellingly, my one clear
  annotation *inconsistency* (short stat-drops labeled `reaction`, wrong prediction #1)
  was a case the spec's rule actually *covered* — I just didn't apply it consistently.
  The spec was right; my execution slipped, which the error analysis then caught.
- **One way implementation diverged:** the spec planned a single Colab T4 fine-tune at
  default hyperparameters. In practice the default run **collapsed** (no `hot_take`
  predictions), so I diverged to a **class-weighted loss + more epochs**, and moved
  training to a local reproducible script ([scripts/train.py](scripts/train.py)) so I
  could iterate quickly. The divergence was driven by a real failure the plan didn't
  anticipate — exactly the kind of thing the eval step exists to surface.

## 9. AI usage

1. **Diagnosing the model collapse.** When the first fine-tune scored worse than the
   baseline and the confusion matrix showed an all-zero `hot_take` column, I worked with
   an AI assistant (Claude) to interpret it. It identified the cause as minority-class
   collapse from unweighted loss on imbalanced data and proposed **inverse-frequency class
   weights**. I implemented that as a `WeightedTrainer` and verified it lifted `hot_take`
   F1 from 0.00 → 0.71. I kept the diagnosis but confirmed the fix empirically rather than
   taking it on faith.
2. **Failure-pattern analysis.** I had the AI scan the 15 misclassified test examples for
   systematic patterns. It flagged the dominant `reaction → analysis` direction and the
   "stat-mention triggers `analysis`" pattern. I **verified each by re-reading** the
   examples — and in doing so caught that several of those "errors" were actually my own
   labeling inconsistencies (wrong prediction #1), which I report honestly rather than
   blaming the model.
3. **Data cleaning.** I used the AI to detect non-comment junk that got copy-pasted with
   the comments (usernames, team-emoji tags, UI buttons, ads) and strip it before
   training — 57 rows removed in the first pass. I reviewed the removed list to confirm
   none were real takes.

*(Disclosure: the pre-labeling helper [scripts/prelabel.py](scripts/prelabel.py) exists
and is documented, but final labels in this dataset were assigned/reviewed by hand. No
labels were accepted from an LLM without human review.)*

## 10. Stretch features

All four attempted. Analyses (2–4) are reproducible via
[scripts/stretch_analysis.py](scripts/stretch_analysis.py) → `outputs/stretch_analysis.json`.

### 10.1 Deployed interface ✅
A working Gradio app ([interface/app.py](interface/app.py)) + CLI
([interface/predict.py](interface/predict.py)), launched with `bash run_demo.sh`. It
accepts a new r/nba post and displays the **predicted label + per-class confidence**
(shown live in the demo video). Loads the saved model from `model/`.

### 10.2 Error-pattern analysis ✅
Beyond the individual misses, one direction dominates the error set: **`reaction → analysis`
accounts for 9 of 15 errors (60%)**. Generalizable statement: *the model misclassifies a
`reaction` post as `analysis` whenever the post name-drops teams, standings, or numbers* —
even when those numbers are mentioned in passing rather than used to argue (e.g. "Celtics
so far are 4th in strength of schedule. Minnesota is tied for 25th."). Evidence: the (true
reaction, pred analysis) confusion cell = 9, while no other off-diagonal cell exceeds 3.
The model keys on the *presence* of statistical vocabulary, not on whether a stat is
load-bearing in an argument.

### 10.3 Confidence calibration ⚠️ (weak)
Binning the 32 test predictions by the model's max-softmax confidence:

| confidence bin | n | accuracy | avg confidence |
|---|---|---|---|
| low (<50%) | 16 | 0.44 | 0.45 |
| med (50–60%) | 9 | 0.67 | 0.55 |
| high (>60%) | 7 | 0.57 | 0.64 |

**Finding: the model is only weakly calibrated.** The encouraging part is the low bin —
when the model is under 50% confident it's right only 44% of the time, so low confidence
genuinely flags uncertainty. But it is **not monotonic at the top**: the >60% bin (0.57) is
*less* accurate than the 50–60% bin (0.67), so a high confidence score is **not** a
reliable guarantee of correctness. Caveat: with only 32 test examples (7 in the high bin)
these estimates are noisy; the takeaway is "confidence is a soft hint, not a trustworthy
probability."

### 10.4 Inter-annotator reliability ⚠️ (disclosed LLM second annotator)
A second, independent labeling of the 32 test comments was produced **blind** by an LLM
(Groq `llama-3.3-70b-versatile`, zero-shot, given only the label definitions — it never saw
my labels). Against my labels:

- **Raw agreement: 16/32 = 50.0%**
- **Cohen's κ = 0.26** (fair agreement)

**Disagreement analysis:** disagreements concentrate on the LLM applying `hot_take` where I
labeled `analysis` (6) or `reaction` (5) — i.e. the second annotator systematically reads
claims as unsupported hot takes, the same bias seen in the baseline confusion matrix. This
tells us two things: (1) the `analysis`/`hot_take`/`reaction` boundary is **genuinely
subjective** — even a strong model agrees with me only at "fair" level, which sets a
realistic ceiling on what any classifier can learn here; (2) my own labels lean toward
crediting posts as `analysis`/`reaction` more than the LLM does.

> **Honest disclosure:** the rubric envisions two *human* annotators. My second annotator is
> an LLM, which is a weaker form of the check. The script accepts `--human_csv` so the same
> κ can be recomputed if a second person labels the 32 examples — drop their labels in a CSV
> with a `label` column and run `python scripts/stretch_analysis.py --human_csv <file>`.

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

# 4. Fine-tune + evaluate (class-weighted loss fixes minority-class collapse)
python scripts/train.py --data data/labeled.csv --epochs 10   # class weights ON by default

# 5. Compare baseline vs fine-tuned + write evaluation_results.json
python scripts/compare.py

# 6. (stretch) Interface — uses the saved model/ folder
python interface/app.py            # Gradio UI
python interface/predict.py "LeBron is washed and it's not close"   # CLI

# 7. (stretch) Calibration + error-pattern + inter-annotator analyses
python scripts/stretch_analysis.py
```

> The results in this README were produced by the local pipeline above (Apple-Silicon
> CPU/MPS, ~2 min). The official Colab starter notebook trains the same model but with
> plain cross-entropy at 3 epochs — that configuration collapses on this dataset (see
> §4), which is why class weights matter.

**Colab path (recommended for training):** open the **official TakeMeter starter
notebook** (File → Save a copy in Drive), set runtime to T4 GPU, add `GROQ_API_KEY` to
Secrets, fill in the label map + CSV upload + Groq prompt, run Sections 1→2→5→3→4→6, then
download `evaluation_results.json` and `confusion_matrix.png` into `outputs/`.

## Demo video
🎥 **3–5 min walkthrough:** https://youtu.be/g_QlZF9lcxI

## Repo layout
```
planning.md                 design doc + decision rules
data/                       sample_examples.csv (template), labeled.csv (yours)
scripts/                    collector, helpers, train, baseline, compare
interface/                  Gradio app + CLI (stretch)
outputs/                    evaluation_results.json, confusion_matrix.png
```
