"""Smoke test of tools/verify_dataset.py on a tiny synthetic fixture (not a real dataset)."""
import importlib.util
import os

import numpy as np
import soundfile as sf
from PIL import Image

spec = importlib.util.spec_from_file_location("verify", os.path.join(os.path.dirname(__file__), "tools", "verify_dataset.py"))
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)


def r(i, m, path, label, split, group):
    return dict(id=i, modality=m, path=path, label=label, source="fixture", generator_or_tool="", license="CC0",
                date_added="2026-12-22", split=split, group_id=group, duration_or_length="", notes="")


def test_report_flags_corrupt_duplicate_leak_and_shortcut(tmp_path, monkeypatch):
    d = tmp_path / "data"; d.mkdir()
    Image.new("RGB", (64, 64), (200, 10, 10)).save(d / "a.png")
    Image.new("RGB", (64, 64), (200, 10, 10)).save(d / "b.png")  # exact duplicate of a
    (d / "bad.jpg").write_bytes(b"not an image")
    sf.write(d / "v.wav", np.random.default_rng(0).normal(0, 0.1, 16000).astype("float32"), 16000)
    (d / "t.txt").write_text("hello world " * 30)
    rows = [r("1", "image", "a.png", "real", "dev", "g1"), r("2", "image", "b.png", "ai", "test", "g1"),
            r("3", "image", "bad.jpg", "ai", "dev", "g2"), r("4", "voice", "v.wav", "real", "dev", "s1"),
            r("5", "text", "t.txt", "ai", "dev", "p1")]
    monkeypatch.setattr(V, "DATA", str(d)); monkeypatch.setattr(V, "REPORTS", str(tmp_path / "reports"))
    monkeypatch.setattr(V, "load", lambda: rows); monkeypatch.setattr(V, "manifest_hash", lambda: "abc")
    V.main()
    rep = (tmp_path / "reports" / "dataset_report.md").read_text(encoding="utf-8")
    assert "CORRUPT 3" in rep and "Exact duplicates: 1 groups" in rep and "LEAKS: image:g1" in rep
    assert "| sr | median 16000" in rep and "`abc`" in rep and "IMBALANCED" in rep
    assert (tmp_path / "reports" / "previews" / "image_real.jpg").exists()
