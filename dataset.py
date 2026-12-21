"""Manifest, validation and the approval gate (plan Rule 1, Sections 6.3-6.5).
DATASET_APPROVED.txt is written ONLY by tools/approve_dataset.py, run by Rushi."""
import csv
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "data", "manifest.csv")
APPROVAL = os.path.join(HERE, "DATASET_APPROVED.txt")
COLUMNS = ["id", "modality", "path", "label", "source", "generator_or_tool", "license", "date_added", "split",
           "group_id", "duration_or_length", "notes"]
MODALITIES, LABELS, SPLITS = {"text", "image", "voice", "video"}, {"real", "ai"}, {"dev", "test"}


def manifest_hash(path=MANIFEST):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def require_approval(manifest=MANIFEST, approval=APPROVAL):
    """Call first in every evaluation or training script. Exits unless the manifest's hash is the approved one."""
    if not os.path.exists(approval):
        sys.exit("Dataset not approved. Rushi must review it and run: python tools/approve_dataset.py")
    approved = open(approval, encoding="utf-8").read().split()[0]
    if manifest_hash(manifest) != approved:
        sys.exit("The manifest changed since approval, so approval is void. Re-verify and re-approve.")


def load(path=MANIFEST):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def validate(rows, root=os.path.dirname(MANIFEST), header=None):
    """Returns a list of problems (empty = valid): columns, labels, splits, files exist, licence present, unique ids."""
    errs = []
    missing = set(COLUMNS) - set(header if header is not None else (rows[0].keys() if rows else COLUMNS))
    if missing:
        return [f"missing columns: {sorted(missing)}"]
    seen = set()
    for r in rows:
        i = r["id"]
        if i in seen:
            errs.append(f"{i}: duplicate id")
        seen.add(i)
        for col, ok in (("modality", MODALITIES), ("label", LABELS), ("split", SPLITS)):
            if r[col] not in ok:
                errs.append(f"{i}: bad {col} {r[col]!r}")
        if not r["license"].strip():
            errs.append(f"{i}: no licence")
        if not r["group_id"].strip():
            errs.append(f"{i}: no group_id")
        if not os.path.exists(os.path.join(root, r["path"])):
            errs.append(f"{i}: file not found {r['path']}")
    return errs


def leakage(rows):
    """group_ids (speaker, source clip, prompt, photo set) that appear in both dev and test. Must be empty."""
    splits = {}
    for r in rows:
        splits.setdefault((r["modality"], r["group_id"]), set()).add(r["split"])
    return sorted(f"{m}:{g}" for (m, g), s in splits.items() if len(s) > 1)
