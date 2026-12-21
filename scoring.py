"""Model loading and score mapping. Every score is P(AI-generated) in 0..1."""
import re

# (task, model id, pinned commit). Swap ids here if one is unavailable; labels are mapped by name in ai_prob.
# See docs/model_cards.md for licence and training data of each.
MODELS = {
    "text": ("text-classification", "Hello-SimpleAI/chatgpt-detector-roberta", "d2b342c61775d5dd0221808a79983ed3b86ffd86"),
    # shortcut: default chosen from the model cards (umm-maybe's own card points to this one for modern / non-art
    # images); confirm or swap after the dev comparison with image_alt.
    "image": ("image-classification", "Organika/sdxl-detector", "b37fede8562cb72b89ec201c0987f96ba21b518a"),
    "image_alt": ("image-classification", "umm-maybe/AI-image-detector", "c7e223baf11bc40528af364ba7bdea030ef42f9e"),
}
AI_LABEL = re.compile(r"\bai\b|artificial|fake|chatgpt|generated|synthetic")
UNCERTAIN = (0.4, 0.6)  # shortcut: fixed band, replace with one tuned on dev data after evaluation
MIN_WORDS = 40  # shortcut: fixed guess for "too short to judge", tune on dev data

_loaded = {}


def ai_prob(preds):
    """Sum the scores of every label that means 'AI-made'; models name their labels differently."""
    if preds and isinstance(preds[0], list):  # some transformers versions nest the list
        preds = preds[0]
    return sum(p["score"] for p in preds if AI_LABEL.search(p["label"].lower()))


def verdict(p):
    return "Likely AI" if p > UNCERTAIN[1] else "Likely human" if p < UNCERTAIN[0] else "Uncertain"


def detector(kind):
    if kind not in _loaded:
        from transformers import pipeline  # imported late: slow, and tests don't need it

        import torch

        task, name, rev = MODELS[kind]
        _loaded[kind] = pipeline(task, model=name, revision=rev, device=0 if torch.cuda.is_available() else -1)
    return _loaded[kind]


def score_text(text, det=None):
    """Returns None when the text is too short to judge."""
    if len(text.split()) < MIN_WORDS:
        return None
    det = det or detector("text")
    return ai_prob(det(text, truncation=True, max_length=512, top_k=None))


def score_image(img, det=None):
    det = det or detector("image")
    return ai_prob(det(img, top_k=None))
