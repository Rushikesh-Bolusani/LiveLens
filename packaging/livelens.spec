# PyInstaller onedir spec for LiveLens. Build with packaging\build.ps1 (keeps all output on D:).
# Data lands in _internal/ next to the frozen modules, so os.path.dirname(__file__)/"models" etc. resolve unchanged.
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
M = os.path.join(ROOT, "models")

datas = [(os.path.join(ROOT, "ui", f), "ui") for f in os.listdir(os.path.join(ROOT, "ui"))
         if os.path.isfile(os.path.join(ROOT, "ui", f))]  # files only: skips ui/_e2e
datas += [(os.path.join(M, f), "models") for f in ("frame_head.pt", "image_head.pt", "text_head.pt", "voice_head.pt")]
for d in ("clip-vit-large-patch14-slim", "wav2vec2-xls-r-300m-slim", "roberta-large-slim"):  # float16 copies only
    datas.append((os.path.join(M, d), os.path.join("models", d)))
datas.append((os.path.join(ROOT, "third_party", "aasist"), os.path.join("third_party", "aasist")))  # AASIST .pth weights
datas += collect_data_files("soundcard")  # cffi header files read at import
HF = r"D:\Downloads\LiveLens_app_v2\build\hf_hub"  # staged real-file copy of Organika/sdxl-detector @ pinned rev (heatmap)
datas.append((HF, "hf_hub"))

hiddenimports = (
    ["clr", "webview.platforms.edgechromium", "webview.platforms.winforms", "soundcard", "soundcard.mediafoundation",
     "mss", "pytesseract", "soxr", "tokenizers",
     "frame_ssl", "image_ssl", "voice_ssl", "text_ssl", "voice", "fusion", "heatmap", "audio_capture",
     "third_party.aasist.AASIST"]
    + collect_submodules("transformers.models.clip")
    + collect_submodules("transformers.models.wav2vec2")
    + collect_submodules("transformers.models.roberta")
    + collect_submodules("transformers.models.auto")
    + collect_submodules("transformers.models.swin")  # heatmap: Organika/sdxl-detector is Swin + ViTImageProcessor
    + collect_submodules("transformers.models.vit")
    + collect_submodules("transformers.pipelines")
)

# Not imported at runtime (cv2: video.py training code; librosa stack: voice.py calls soxr directly). Keep sympy/mpmath.
EXCLUDES = ["pytest", "_pytest", "tools", "cv2", "matplotlib", "IPython", "tkinter", "torchvision", "torchaudio",
            "tensorboard", "pandas", "librosa", "numba", "llvmlite", "scipy", "joblib", "pooch", "soundfile", "sklearn",
            "pyarrow", "networkx", "pip", "setuptools", "PyInstaller", "pygments", "rich", "typer", "narwhals",
            "pydantic", "pydantic_core", "hf_xet",
            "kernels"]  # optional HF hub kernels: needs its json data and the network; transformers skips it when absent
SMOKE = os.environ.get("LIVELENS_SMOKE")  # path to smoke runtime hook; adds console LiveLens-smoke.exe (same bundle)
HOOKS = [os.path.join(SPECPATH, "rthook_livelens.py")] + ([SMOKE] if SMOKE else [])

a = Analysis(
    [os.path.join(ROOT, "app.py")],
    pathex=[ROOT],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=EXCLUDES,
    runtime_hooks=HOOKS,
    # transformers as plain .py files: its auto_docstring splits inspect.getsourcefile() paths, which are relative
    # (and too short) for modules inside the PYZ archive -> IndexError at import.
    module_collection_mode={"transformers": "py"},
    noarchive=False,
)
DROP = ("pywebview-android.jar",  # Android-only. Keep all win-* runtimes: edgechromium.py looks up all three at import
        # CUDA libs no torch binary links and LiveLens never uses (multi-GPU solver, profiler, FFTW shim): self-test
        # scores identical without them. Keep cudnn_adv / nvrtc .alt / curand: they can load on demand on other GPUs.
        "torch/lib/cusolverMg64_12.dll", "torch/lib/nvperf_host.dll", "torch/lib/cufftw64_12.dll")
a.datas = [t for t in a.datas if not any(d in t[0].replace("\\", "/") for d in DROP)]
a.binaries = [t for t in a.binaries if not any(d in t[0].replace("\\", "/") for d in DROP)]
pyz = PYZ(a.pure)
ICON = os.path.join(ROOT, "ui", "livelens.ico")  # made by tools/make_logo.py
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="LiveLens", console=False, upx=False, icon=ICON)
parts = [exe, a.binaries, a.datas]
if SMOKE:  # same Analysis, console exe; the smoke hook only acts when run as LiveLens-smoke.exe
    parts.insert(1, EXE(pyz, a.scripts, [], exclude_binaries=True, name="LiveLens-smoke", console=True, upx=False, icon=ICON))

coll = COLLECT(*parts, name="LiveLens", upx=False)
