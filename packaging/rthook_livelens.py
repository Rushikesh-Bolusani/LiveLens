# PyInstaller runtime hook (runs only in the frozen app, before app.py).
import os
import sys

os.environ["HF_HUB_CACHE"] = os.path.join(sys._MEIPASS, "hf_hub")  # bundled Organika/sdxl-detector (heatmap)
os.environ["HF_HUB_OFFLINE"] = "1"  # never reach the network for models
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ["USE_HUB_KERNELS"] = "0"  # `kernels` is not bundled; scores are identical with it off (checked in the venv)
# Windowed builds have no console: sys.stdout/stderr are None, and tqdm/logging writes would raise.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")
