"""Prepare a fresh clone for offline use: pinned encoders, HF pipelines, Tesseract, trained heads.

  python tools/setup_models.py          # download what is missing, then report
  python tools/setup_models.py --check  # report only, no downloads
"""
import argparse
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
MODELS = os.path.join(ROOT, "models")


def encoder(mod, check):
    if check:
        return os.path.exists(os.path.join(mod.LOCAL, "config.json")), mod.LOCAL
    return True, mod.fetch_encoder()


def text_encoder(check):
    import text_ssl

    if not text_ssl.available():
        return False, "no text_head.pt"
    name = text_ssl.head()[1]
    local = os.path.join(MODELS, name)
    if check:
        return os.path.exists(os.path.join(local, "config.json")), local
    return True, text_ssl.fetch_encoder(name)


def pipeline(kind, check):
    import scoring

    _, name, rev = scoring.MODELS[kind]
    if check:
        from huggingface_hub import try_to_load_from_cache

        hit = try_to_load_from_cache(name, "config.json", revision=rev)
        return isinstance(hit, str), f"{name}@{rev[:8]} (HF cache)"
    scoring.detector(kind)
    return True, name


def tesseract(_check):
    from PIL import Image

    import livelens

    try:
        livelens.ocr(Image.new("RGB", (64, 32), "white"))
        return True, "tesseract"
    except Exception as e:  # pytesseract raises TesseractNotFoundError, or ImportError if pytesseract is missing
        return False, f"{type(e).__name__}: install with `winget install UB-Mannheim.TesseractOCR`"


def head(name):
    p = os.path.join(MODELS, name)
    return os.path.exists(p), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only report, download nothing")
    check = ap.parse_args().check
    import frame_ssl
    import voice_ssl

    steps = [
        ("voice encoder", True, lambda: encoder(voice_ssl, check)),
        ("frame encoder", True, lambda: encoder(frame_ssl, check)),
        ("text encoder", False, lambda: text_encoder(check)),
        ("image pipeline", True, lambda: pipeline("image", check)),
        ("text pipeline", True, lambda: pipeline("text", check)),
        ("tesseract OCR", True, lambda: tesseract(check)),
        ("voice_head.pt", True, lambda: head("voice_head.pt")),
        ("frame_head.pt", True, lambda: head("frame_head.pt")),
        ("image_head.pt", False, lambda: head("image_head.pt")),
        ("text_head.pt", False, lambda: head("text_head.pt")),
    ]
    rows, bad = [], 0
    for name, required, fn in steps:
        try:
            ok, info = fn()
        except Exception as e:
            ok, info = False, f"{type(e).__name__}: {e}"
        status = "OK" if ok else ("MISSING" if required else "optional, missing")
        bad += not ok and required
        rows.append((name, status, str(info)))
    w = max(len(r[0]) for r in rows)
    print(f"\n{'item'.ljust(w)}  {'status'.ljust(17)}  detail")
    for n, s, i in rows:
        print(f"{n.ljust(w)}  {s.ljust(17)}  {i}")
    if any(r[0].endswith("head.pt") and r[1] == "MISSING" for r in rows):
        print("\nMissing heads: train them with tools/train_voice.py / tools/train_video.py.")
    print("\nAll required items OK." if not bad else f"\n{bad} required item(s) missing.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
