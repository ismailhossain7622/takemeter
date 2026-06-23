"""Deployed interface (stretch). A Gradio app: paste an r/nba post, get the predicted
label + confidence + full probability breakdown.

Run:
    pip install gradio transformers torch
    python interface/app.py            # then open the printed local URL
    python interface/app.py --model path/to/model

Requires the fine-tuned model saved to `model/` (train.py does this, or download the
`takemeter_model` folder from Colab and point --model at it).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from predict import classify  # noqa: E402

EXAMPLES = [
    "Boston's defense fell off after the break: top-3 D-rating before, 14th after, almost entirely on interior FG% allowed.",
    "LeBron is the most overrated playoff performer of all time and it's not close.",
    "BRO WHAT WAS THAT BUZZER BEATER I'm literally shaking",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    if not os.path.isdir(args.model):
        sys.exit(f"Model dir '{args.model}' not found. Train first (scripts/train.py) "
                 "or download takemeter_model from Colab and pass --model.")

    import gradio as gr

    def run(text):
        if not text.strip():
            return "—", {}
        label, conf, dist = classify(text, args.model)
        return f"{label}  ({conf:.1%} confident)", dist

    demo = gr.Interface(
        fn=run,
        inputs=gr.Textbox(lines=4, label="r/nba post or comment",
                          placeholder="Paste a take..."),
        outputs=[gr.Label(label="Prediction"),
                 gr.Label(label="Confidence by class", num_top_classes=3)],
        title="TakeMeter — r/nba Discourse Classifier",
        description="analysis = supported argument · hot_take = unsupported claim · "
                    "reaction = emotional response",
        examples=EXAMPLES,
    )
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
