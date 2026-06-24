# TakeMeter — Planning

> Working design notes, written **before** data collection. The README is the polished
> final report; this file is the reasoning behind every decision.

---

## 1. Community

**Chosen community: r/nba** (and adjacent NBA game/discussion threads).

**Why this community.** NBA discourse is unusually varied in quality *within the same
thread*. A single game thread will contain a genuinely sharp tactical breakdown, a
confident-but-unsupported "X is washed" declaration, and a flood of pure emotional
reactions — often within seconds of each other. That natural variance is exactly what a
discourse-quality classifier needs: the same topic produces text spanning the whole
quality spectrum, so the labels measure *how* something is said, not *what* it is about.

**Why it fits a classification task.** The community itself already talks about discourse
in these terms — "that's a hot take," "actual analysis," "we're so back" reaction posts.
The distinctions are native to how participants evaluate each other, which is the
project's bar for "grounded in community norms." There is also effectively unlimited
public text available via Reddit's public JSON endpoints.

---

## 2. Labels (3 labels)

The classifier measures **the reasoning posture of a take**, not whether the opinion is
correct or whether the post is "good." Three mutually exclusive labels:

### `analysis`
**Definition:** A post that makes a structured claim supported by *specific, verifiable
evidence* — statistics, tactical/film observation, or historical comparison — such that
the reasoning would stand even if the opinion framing were removed.

Examples:
1. "People sleep on how good Jokic's passing out of the short roll is — when he catches it
   at the nail, the weak-side defender has to commit, and that's where Gordon gets his
   backdoor cuts. It's a read, not luck."
2. "Boston's defense fell off because they switched everything and got hunted in the
   post. Their defensive rating was top-3 before the All-Star break and 14th after, almost
   entirely on interior FG% allowed."

### `hot_take`
**Definition:** A bold, confident *opinion* asserted without genuine supporting evidence.
The claim might be true, but the post declares rather than argues. Any "evidence" present
is vague, cherry-picked, or decorative — there to sound credible, not to reason.

Examples:
1. "LeBron is the most overrated playoff performer of all time and it's not close."
2. "Wemby is already a top-5 player in the league. Easily."

### `reaction`
**Definition:** An immediate emotional response to a specific moment or event. Little to
no argument — the post is expressing a feeling, not making a claim about the game.

Examples:
1. "BRO WHAT WAS THAT BUZZER BEATER 😭😭 I'm shaking"
2. "we are SO back. i can't breathe lmaooo"

---

## 3. Hard edge cases & decision rules

Ambiguity is expected. These rules are decided *now* so annotation is consistent.

**Edge case A — the one-stat declaration (`analysis` vs `hot_take`).**
> "LeBron is overrated — his playoff record vs top seeds is below .500."

It cites a stat, so it *looks* like analysis, but the stat is cherry-picked to support an
accusatory conclusion rather than to reason toward one.
**Rule:** If the evidence would support the claim even with the opinion framing removed,
and is presented as part of a reasoning chain → `analysis`. If a single stat is bolted
onto a verdict for rhetorical effect → `hot_take`. *This example → `hot_take`.*

**Edge case B — the emotional take with a buried argument (`reaction` vs `hot_take`/`analysis`).**
> "I'm DONE with this team omg they can't guard anybody, every possession it's a blown
> switch 😭"

Emotional tone, but it names a real recurring problem (blown switches).
**Rule:** Tone does not decide the label — *content* does. If you remove the emotion and a
substantive claim remains, label by that claim (`hot_take` if asserted, `analysis` if
supported). If removing the emotion leaves nothing, it's `reaction`. *This example →
`hot_take`* (claim present, asserted, not supported).

**Edge case C — the rhetorical question.**
> "How is this man not an All-Star??"

**Rule:** Treat as the underlying assertion ("he should be an All-Star"). Unsupported →
`hot_take`. If it continues into stats/reasoning → `analysis`. Pure venting with no claim
("HOW IS THIS REAL 😭") → `reaction`.

**Edge case D — short low-information posts.**
> "trash." / "elite." / "cooked."

**Rule:** A bare verdict with zero reasoning and no clear emotional-moment trigger →
`hot_take` (it asserts a position). A bare emotional exclamation tied to a moment →
`reaction`. When genuinely empty of both, default to `hot_take` and log it.

*(Three real difficult cases encountered during annotation will be appended in Milestone 3.)*

---

## 4. Data collection plan

- **Source:** r/nba via Reddit's public `.json` endpoints (no auth, public content only).
  Pull from hot/top listings and game/post-game thread comment trees to maximize quality
  variance. Script: `scripts/collect_reddit.py`.
- **Volume target:** ≥ 240 raw candidates collected, trimmed to ≥ 200 labeled.
- **Per-label target:** ~⅓ each. Floor of **20% per label**, ceiling **70%** (project rule).
  `reaction` is naturally abundant and `analysis` is scarce, so I will over-collect from
  longer comments and post-game tactical threads to lift the `analysis` count.
- **If a label is underrepresented after 200:** targeted second pass — for `analysis`,
  pull from `/r/nba/search` on tactical keywords ("rotation", "defensive rating",
  "splits") and from r/nbadiscussion; for balance, downsample the majority label rather
  than ship an imbalanced set.

---

## 5. Evaluation metrics

Accuracy alone is insufficient because the label distribution is uneven and the *cost* of
errors differs by class. Metrics used:

- **Overall accuracy** — headline number, and the baseline-vs-fine-tuned comparison.
- **Per-class precision / recall / F1** — the real story. The hard boundary is
  `analysis` vs `hot_take`; I specifically watch **`analysis` recall** (does the model
  actually catch real analysis, or collapse it into `hot_take`?) and **`hot_take`
  precision** (is it over-predicting the easy majority-ish class?).
- **Macro-F1** — weights all three classes equally so a strong `reaction` score can't
  hide a failure on `analysis`.
- **Confusion matrix** — to read the *direction* of errors (e.g. analysis→hot_take).

**Why these:** the task's whole point is the `analysis`/`hot_take` boundary; a model that
nails `reaction` (easy, emoji-laden) but can't separate the other two has failed the task
even if accuracy looks fine. Macro-F1 + the confusion matrix expose that.

---

## 6. Definition of success

- **Minimum viable:** fine-tuned model **beats the zero-shot Groq baseline on macro-F1**,
  and every class has **F1 ≥ 0.50** (no class collapses to ~0).
- **Genuinely useful / "deployable":** **macro-F1 ≥ 0.70** with **`analysis` recall ≥ 0.60**
  — i.e. it reliably surfaces real analysis, the thing a community-quality tool exists to
  do. Confidence scores should be at least loosely calibrated (a stretch goal to verify).
- **Honesty check:** if accuracy is suspiciously high (>0.95) on this subjective task,
  treat it as a red flag for label leakage or labels that are too easy, and investigate
  before reporting.

These thresholds are objective: at the end I can state yes/no on each.

---

## 7. AI Tool Plan

Three places AI tools help on this (data/design) project — not code generation.

**a. Label stress-testing.** Before annotating, feed the label definitions + edge-case
rules to an LLM and ask for 8–10 posts that sit *on the boundary* between two labels. If I
can't cleanly classify its output, the definitions need tightening first. Helper:
`scripts/stress_test_labels.py` (Groq). Any definition changes get logged in §3.

**b. Annotation assistance (pre-labeling).** I will optionally use Groq to pre-label each
candidate post, then **review and correct every single one** by hand — the pre-label is a
starting guess, not the final label. The collector CSV carries a `prelabel` column and a
`prelabeled` flag so it's auditable, and this is disclosed in the README's AI usage
section. Skimming is explicitly *not* allowed; every row is read.

**c. Failure analysis.** After evaluation, paste the misclassified test examples into an
LLM and ask it to find systematic patterns (label pair confused, post length, sarcasm,
short low-info posts). Then re-read the flagged examples myself to confirm or discard each
claimed pattern before it goes in the report.

---

## 8. Stretch features (update before starting each)

All four stretch features attempted (updated before starting, per the spec):

1. **Deployed interface** ✅ — Gradio app (`interface/app.py`) + CLI (`interface/predict.py`),
   launched via `run_demo.sh`. Accepts a post, shows predicted label + per-class confidence.
   Demonstrated in the demo video.
2. **Error-pattern analysis** ✅ — quantify the dominant error direction across the test
   set (not just list individual misses) and state a generalizable failure mode with
   counts. Verified against the confusion matrix.
3. **Confidence calibration** ✅ — bin the fine-tuned model's test predictions by
   confidence and check whether higher-confidence bins are actually more accurate.
   Computed in `scripts/stretch_analysis.py`.
4. **Inter-annotator reliability** ⚠️ (disclosed variant) — a second *independent*
   labeling of the 32 test comments was produced by an LLM (Groq, zero-shot, blind to my
   labels), and I report Cohen's κ + % agreement + a disagreement analysis vs my labels.
   **Disclosure:** the rubric envisions two *humans*; my second annotator is an LLM. The
   same `scripts/stretch_analysis.py` accepts a human annotator's CSV column to recompute
   κ for full credit if a second person labels them. Honest limitation, stated in README.
