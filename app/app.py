import json

import gradio as gr

from predict import LeafClassifier, check_photo

cfg = json.load(open("model_config.json"))
clf = LeafClassifier(cfg["model_repo"], cfg.get("revision", "main"))


def classify(image):
    if image is None:
        return {}, "Please upload a photo."
    problem = check_photo(image, cfg.get("min_brightness", 0), cfg.get("min_green_share", 0), cfg.get("min_size", 0))
    if problem:
        return {}, f"Please take another photo: {problem}."
    probs = clf.predict_proba(image)[0]
    scores = {clf.labels[i]: float(p) for i, p in enumerate(probs)}
    best = max(scores, key=scores.get)
    if scores[best] < cfg.get("confidence_threshold", 0):
        return scores, f"Not sure ({scores[best]:.0%}). Please send this photo to a plant expert."
    return scores, f"{best} ({scores[best]:.0%} confident)"


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Photo of a bean leaf"),
    outputs=[gr.Label(num_top_classes=3, label="Model output"), gr.Textbox(label="Advice")],
    title=f"Bean leaf checker (model {cfg.get('revision')})",
    description="Teaching demo for MK:U AI for Strategic Impact. Not for real crop decisions.",
)

demo.launch()
