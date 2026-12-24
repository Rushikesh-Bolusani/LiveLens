"""Opt-in "Wrong verdict?" corrections, kept on this PC in %LOCALAPPDATA%\\LiveLens. A saved line holds only detector
numbers (the encoder features the head scored, its probability, the user's label), never the capture, its text, image
or sound, nor any path, URL or window title. tools/retrain_from_feedback.py refits a head from them; head() in each
*_ssl module prefers a refitted head found here (load_head)."""
import datetime
import json
import os
import sys

VERSION = "1.0.0"  # shortcut: copied from packaging/livelens.iss MyAppVersion, keep the two in step
SOURCE = {"text": "text_ssl", "image": "image_ssl", "voice": "voice_ssl", "video": "frame_ssl"}  # mode -> module whose head scored it


def home():
    return os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "LiveLens")


def _settings_path():
    return os.path.join(home(), "settings.json")


def feedback_path():
    return os.path.join(home(), "feedback.jsonl")


def settings():
    try:
        with open(_settings_path(), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def consent():
    """True / False once the user answered the one-time question, None before."""
    return settings().get("feedback_consent")


def set_consent(ok):
    s = settings()
    s["feedback_consent"] = bool(ok)
    os.makedirs(home(), exist_ok=True)
    with open(_settings_path(), "w", encoding="utf-8") as f:
        json.dump(s, f)


def take(mode):
    """The features the mode's head scored last (a tensor), or None (v1 model, or nothing scored). Every module's copy
    is dropped here, so features live only in the caller's pending slot until the user answers or the window closes."""
    m = sys.modules.get(SOURCE.get(mode, ""))
    f = getattr(m, "last", None)
    forget()
    return f


def forget():
    for name in SOURCE.values():
        if name in sys.modules:
            sys.modules[name].last = None


def record(mode, p, label, feat):
    """Append one correction if the user agreed to saving; returns True when a line was written."""
    if consent() is not True or feat is None or label not in (0, 1) or mode not in SOURCE:
        return False
    import numpy as np

    f = np.asarray(feat.float() if hasattr(feat, "float") else feat, dtype=np.float64)  # float64: rounds to exact 4 dp in JSON
    line = {"t": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "mode": mode, "p": round(float(p), 4),
            "label": int(label), "feat": np.round(f, 4).tolist(), "app": VERSION}
    os.makedirs(home(), exist_ok=True)
    with open(feedback_path(), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(line) + "\n")
    return True


def load_head(shipped):
    """Checkpoint dict for a head: the refitted one in %LOCALAPPDATA%\\LiveLens\\heads if it is present and matches the
    shipped head's design (same config, encoder and weight shapes), else the shipped one."""
    import torch

    ck = torch.load(shipped, map_location="cpu")
    user = os.path.join(home(), "heads", os.path.basename(shipped))
    if os.path.exists(user):
        try:
            u = torch.load(user, map_location="cpu")
            same = u["config"] == ck["config"] and u.get("encoder_name") == ck.get("encoder_name") and \
                {k: v.shape for k, v in u["state"].items()} == {k: v.shape for k, v in ck["state"].items()}
            if same:
                return u
        except Exception:  # unreadable / foreign file: the shipped head is always a safe fallback
            pass
    return ck
