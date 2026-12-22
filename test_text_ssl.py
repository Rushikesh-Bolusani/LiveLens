import random

import text_ssl as T
from tools.train_text import crop_pair, ocr_noise


def test_normalise_undoes_ocr_layout():
    assert T.normalise("an exam-\nple of  OCR\ttext\u200b\n\nhere") == "an example of OCR text here"
    assert T.normalise("well-known fact") == "well-known fact"  # a real hyphen stays


def test_crop_pair_same_length_and_deterministic():
    a, b = " ".join(f"h{i}" for i in range(500)), " ".join(f"a{i}" for i in range(120))
    p = crop_pair(a, b, "src1")
    assert p == crop_pair(a, b, "src1") and len(p[0].split()) == len(p[1].split()) <= 120
    assert 40 <= len(p[0].split()) and crop_pair(a, "too short", "src1") is None


def test_ocr_noise_keeps_most_words_after_normalise():
    text = " ".join(["the quick brown fox jumps over the lazy dog near information retrieval systems"] * 10)
    noisy = ocr_noise(text, random.Random(0))
    assert "\n" in noisy and noisy != text
    clean, back = text.split(), T.normalise(noisy).split()
    same = sum(x == y for x, y in zip(clean, back))
    assert abs(len(back) - len(clean)) <= 6 and same / len(clean) > 0.5


def test_short_text_is_not_judged():
    assert T.score_text("only a few words here") is None  # returns before any model is loaded
