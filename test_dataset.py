import csv
import pytest
import dataset as D


def write(tmp_path, rows):
    (tmp_path / "a.wav").write_bytes(b"x")
    p = tmp_path / "manifest.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, D.COLUMNS); w.writeheader(); w.writerows(rows)
    return p


def row(i, split="dev", group="spk1", **kw):
    r = dict(id=i, modality="voice", path="a.wav", label="real", source="own", generator_or_tool="", license="CC-BY",
             date_added="2026-12-22", split=split, group_id=group, duration_or_length="4", notes="")
    r.update(kw); return r


def test_valid_manifest_passes(tmp_path):
    p = write(tmp_path, [row("1"), row("2", split="test", group="spk2")])
    rows = D.load(p)
    assert D.validate(rows, root=tmp_path) == [] and D.leakage(rows) == []


def test_validation_catches_each_problem(tmp_path):
    rows = [row("1", label="maybe"), row("1", license=""), row("3", path="missing.wav"), row("4", split="train")]
    errs = " | ".join(D.validate(rows, root=tmp_path))
    for bit in ["bad label", "duplicate id", "no licence", "file not found", "bad split"]:
        assert bit in errs
    assert D.validate([], header=["id", "path"])[0].startswith("missing columns")


def test_split_leakage_detected():
    rows = [row("1", group="spk1"), row("2", split="test", group="spk1"), row("3", split="test", group="spk2")]
    assert D.leakage(rows) == ["voice:spk1"]


def test_require_approval_blocks_until_approved_and_on_change(tmp_path):
    m, a = write(tmp_path, [row("1")]), tmp_path / "APPROVED.txt"
    with pytest.raises(SystemExit):
        D.require_approval(m, a)  # never approved
    a.write_text(D.manifest_hash(m) + "\napproved\n")
    D.require_approval(m, a)  # approved and unchanged: passes
    with open(m, "a") as f: f.write("2,voice,a.wav,ai,x,tts,CC,2026,dev,spk3,4,\n")
    with pytest.raises(SystemExit, match="changed"):
        D.require_approval(m, a)
