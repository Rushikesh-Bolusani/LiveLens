import json
import os

import numpy as np
import pytest
import torch

import feedback
import image_ssl
from tools import retrain_from_feedback as R


@pytest.fixture(autouse=True)
def appdata(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    return tmp_path


def test_record_respects_consent_and_keeps_only_numbers():
    f = torch.rand(768)
    assert feedback.consent() is None and not feedback.record("image", 0.8, 0, f)  # not asked yet: nothing stored
    feedback.set_consent(False)
    assert not feedback.record("image", 0.8, 0, f) and not os.path.exists(feedback.feedback_path())
    feedback.set_consent(True)
    assert feedback.record("image", 0.81234567, 0, f)
    lines = open(feedback.feedback_path()).read().splitlines()
    assert len(lines) == 1
    r = json.loads(lines[0])
    assert set(r) == {"t", "mode", "p", "label", "feat", "app"}  # no capture, text, path, URL or window title
    assert r["mode"] == "image" and r["p"] == 0.8123 and r["label"] == 0 and len(r["feat"]) == 768
    assert all(round(v, 4) == v for v in r["feat"])
    assert json.load(open(os.path.join(feedback.home(), "settings.json"))) == {"feedback_consent": True}


def test_take_hands_over_and_forgets():
    image_ssl.last = torch.ones(768)
    assert feedback.take("image") is not None and image_ssl.last is None
    assert feedback.take("image") is None


def test_load_head_falls_back_to_shipped(appdata):
    shipped = os.path.join(R.MODELS, "image_head.pt")
    os.makedirs(appdata / "LiveLens" / "heads")
    (appdata / "LiveLens" / "heads" / "image_head.pt").write_bytes(b"not a head")
    assert feedback.load_head(shipped)["trained_on"] == torch.load(shipped)["trained_on"]


def write(path, n, mode="image", dim=768):
    rng = np.random.default_rng(0)
    with open(path, "w") as f:
        for i in range(n):
            f.write(json.dumps({"mode": mode, "p": 0.9, "label": i % 2, "feat": rng.normal(size=dim).round(4).tolist()}) + "\n")
        f.write(json.dumps({"mode": mode, "p": 0.9, "feat": [0.0] * dim}) + "\n")  # no user label: never trained on


def dev():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 768)).astype(np.float32)
    s = R.predict(R.build("image", torch.load(os.path.join(R.MODELS, "image_head.pt"))), X)
    return X, (s > np.median(s)).astype(int)  # labels the shipped head gets right: any change can only tie or lose


def test_retrain_refuses_under_20(tmp_path):
    fb = tmp_path / "fb.jsonl"
    write(fb, 19)
    assert len(R.corrections("image", fb)) == 19
    assert R.retrain("image", fb, dev=dev(), out_dir=tmp_path / "heads") is None
    assert not (tmp_path / "heads").exists()


def test_retrain_keeps_old_head_when_new_is_worse(tmp_path):
    fb = tmp_path / "fb.jsonl"
    write(fb, 24)

    def worse(h, X, y):
        h = R.copy.deepcopy(h)
        h.mlp[-1].weight.data *= -1  # flips the ranking
        return h

    assert R.retrain("image", fb, dev=dev(), out_dir=tmp_path / "heads", fit=worse) is False
    assert not (tmp_path / "heads").exists()
    assert R.retrain("image", fb, dev=dev(), out_dir=tmp_path / "heads", fit=lambda h, X, y: h) is True  # no worse: kept
    assert (tmp_path / "heads" / "image_head.pt").exists()


def test_retrain_real_refit_runs(tmp_path):
    fb = tmp_path / "fb.jsonl"
    write(fb, 24)
    assert R.retrain("image", fb, dev=dev(), out_dir=tmp_path / "heads") in (True, False)
