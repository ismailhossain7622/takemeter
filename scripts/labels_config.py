"""Single source of truth for labels, definitions, and the Groq classification prompt.
Imported by the baseline, the pre-labeler, the stress-tester, and the interface so the
taxonomy never drifts between components."""

# Order fixes the integer ids used by the fine-tuned model (id2label).
LABELS = ["analysis", "hot_take", "reaction"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

DEFINITIONS = {
    "analysis": (
        "A structured claim supported by specific, verifiable evidence — statistics, "
        "tactical/film observation, or historical comparison. The reasoning would stand "
        "even if the opinion framing were removed."
    ),
    "hot_take": (
        "A bold, confident opinion asserted WITHOUT genuine supporting evidence. The claim "
        "may be true, but the post declares rather than argues. Any evidence is vague, "
        "cherry-picked, or decorative."
    ),
    "reaction": (
        "An immediate emotional response to a specific moment or event. Little to no "
        "argument — the post expresses a feeling, not a claim about the game."
    ),
}

# Zero-shot prompt for the Groq baseline (Milestone 4). Must instruct the model to output
# ONLY the label string so the parser stays simple.
def build_prompt(text):
    defs = "\n".join(f"- {l}: {DEFINITIONS[l]}" for l in LABELS)
    return f"""You are classifying the discourse quality of a single r/nba post or comment.

Choose EXACTLY ONE label from this set and respond with ONLY that label word, nothing else:

{defs}

Decision rules:
- Tone does not decide the label; content does. Strip the emotion: if a supported claim \
remains -> analysis; if an unsupported claim remains -> hot_take; if nothing remains -> reaction.
- A single stat bolted onto a verdict for effect is hot_take, not analysis.

Post:
\"\"\"{text}\"\"\"

Label:"""

SYSTEM_PROMPT = (
    "You are a precise text classifier. You always answer with exactly one of the allowed "
    "label words and no other text, punctuation, or explanation."
)
