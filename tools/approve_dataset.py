"""Run by Rushi ONLY, after reviewing reports/dataset_report.md and the previews. Records approval of the exact manifest."""
import datetime
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import APPROVAL, MANIFEST, leakage, load, manifest_hash, validate  # noqa: E402

rows = load()
problems = validate(rows) + [f"leak {g}" for g in leakage(rows)]
if problems:
    sys.exit("Cannot approve, the manifest has problems:\n  " + "\n  ".join(problems[:20]))
h = manifest_hash()
print(f"Manifest: {MANIFEST}\nRows: {len(rows)}\nSHA-256: {h}")
if input("Have you reviewed the report and previews, and do you approve this dataset? Type yes: ").strip() != "yes":
    sys.exit("Not approved.")
with open(APPROVAL, "w", encoding="utf-8") as f:
    f.write(f"{h}\napproved {datetime.datetime.now().isoformat(timespec='seconds')}, {len(rows)} rows\n")
print("Approved. Any change to the manifest voids this.")
