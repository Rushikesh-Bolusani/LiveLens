# Windows installer (Inno Setup)

`packaging/livelens.iss` turns the PyInstaller folder `D:\Downloads\LiveLens_app_v2\build\dist\LiveLens\` into a
per-user setup: no admin, installs to `%LOCALAPPDATA%\Programs\LiveLens`, Start menu shortcut, optional desktop
shortcut, uninstaller in Settings > Apps. Licences/attributions: `packaging/THIRD_PARTY.md` (shown before install,
copied to the install folder).

## Build

1. Install Inno Setup 6 (not on this PC as of 23 Dec 2026; needs the network, ~5 MB):
   `winget install JRSoftware.InnoSetup` (add `--scope user` to get `%LOCALAPPDATA%\Programs\Inno Setup 6` without admin).
2. Build the app folder first (`packaging/build.ps1`).
3. From the repo root (`ll`):
   ```
   "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" packaging\livelens.iss
   ```
   (or `C:\Program Files (x86)\Inno Setup 6\ISCC.exe` for a machine install). Output goes to
   `D:\Downloads\LiveLens_app_v2\build\installer\`. C: is full, so if ISCC complains about temp space, run it with
   `set TEMP=D:\Downloads\LiveLens_app_v2\build\tmp` first.
   `/DBundleTesseract=0` builds without the bundled Tesseract (see below).

Expect a long compile: lzma2/ultra64 + solid over ~5 GB takes tens of minutes and several GB of RAM.
If that is too slow, add `LZMANumBlockThreads=4` under `[Setup]` (faster, slightly bigger output).

## Size and the 2 GB GitHub limit (disk spanning)

The payload is ~2 GB of float16 model weights (barely compressible) + ~3 GB of torch/CUDA DLLs (compress roughly
in half) + ~120 MB Tesseract (to ~28 MB, measured). The compressed setup will be well over 2 GB, and GitHub Releases
refuses any single file over 2 GiB. So the script sets `DiskSpanning=yes`, `DiskSliceSize=2000000000`, producing:

```
LiveLens-1.0.0-setup.exe      (small, the wizard)
LiveLens-1.0.0-setup-1.bin    (<= 2.0 GB)
LiveLens-1.0.0-setup-2.bin    ...
```

Trade-off: users must download **all** files into the **same folder** and run the .exe; a missing .bin makes setup
ask for "disk 2". Upload every file to the same Release and say so in the release notes. Alternatives: one file
(set `DiskSpanning=no`; Inno allows up to 4.2 GB, but then host it outside GitHub Releases, e.g. Google Drive), or
make the app smaller (CPU-only torch would drop most of the 3 GB, at the cost of speed - not done here).

## WebView2

Windows 11 has the Evergreen WebView2 Runtime; a few Windows 10 PCs do not. On start, setup reads `pv` under
`HKLM\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}` and the same path
under `HKCU\Software\...` (Microsoft's documented check: missing, empty or `0.0.0.0` = not installed). If missing, it
offers to open https://developer.microsoft.com/microsoft-edge/webview2/consumer/ and continues installing. Not
bundled. This PC: runtime 159.0.4402.78 present.

## Tesseract (OCR for text mode): recommendation = bundle it

This PC: Tesseract 5.4.0.20240606 (UB Mannheim build) in `C:\Program Files\Tesseract-OCR` (registry
`HKLM\SOFTWARE\Tesseract-OCR`), **not on PATH** (`where tesseract` finds nothing; `livelens.py` uses its hard-coded
default path). Licence: Apache-2.0 (checked: `doc\LICENSE` in the install), so redistribution is allowed with the
licence text, which the script ships as `{app}\tesseract\LICENSE.txt`.

Bundling costs ~120 MB on disk, ~28 MB in the download, and removes a second installer that needs admin. Minimal set
(computed from the PE import tables of `tesseract.exe`, then tested: a copy with only these files, run with a bare
PATH, read a rendered test line correctly):

- `tesseract.exe` (1.6 MB)
- 26 DLLs: libLerc, libarchive-13, libb2-1, libbz2-1, libcrypto-3-x64, libdeflate, libexpat-1, libgcc_s_seh-1,
  libgif-7, libiconv-2, libjbig-0, libjpeg-8, libleptonica-6, liblz4, liblzma-5, libopenjp2-7, libpng16-16,
  libsharpyuv-0, libstdc++-6, libtesseract-5 (97 MB), libtiff-6, libwebp-7, libwebpmux-3, libwinpthread-1, libzstd,
  zlib1
- `tessdata\eng.traineddata` (4.1 MB); found next to the exe, no `TESSDATA_PREFIX` needed.

Not needed (training tools only): ICU, pango, cairo, glib, harfbuzz, fontconfig and the other ~25 DLLs, all
training `.exe`s, `osd.traineddata`, the Java/ScrollView files.

**Code change needed in `livelens.py` `ocr()`** (not made here), so the bundled copy is used first:

```python
bundled = os.path.join(os.path.dirname(sys.executable), "tesseract", "tesseract.exe")  # installer's copy
if getattr(sys, "frozen", False) and os.path.exists(bundled):
    pytesseract.pytesseract.tesseract_cmd = bundled
elif not shutil.which("tesseract") and os.path.exists(win_default):
    pytesseract.pytesseract.tesseract_cmd = win_default
```

Until that lands the bundled copy is unused (harmless; the PATH / Program Files lookup still works). If you prefer
Tesseract as a prerequisite instead, build with `/DBundleTesseract=0`; setup then warns (with the UB Mannheim link)
when Tesseract is not on PATH or in Program Files.

Licence caution: `libjbig-0.dll` (jbigkit) is, to my knowledge, GPL-2.0-or-later. Tesseract runs as a separate
process, so LiveLens's own code is not affected, but distributing that DLL means offering its source (link to
jbigkit). Not verified online; check before a public release.

## Licences: what was verified

From the repo's own docs (`docs/model_cards.md`, `docs/datasets.md`, `reports/*.md`, `README.md`, source pins):
CLIP ViT-L/14 MIT, XLS-R 300M Apache-2.0, RoBERTa-large MIT, AASIST MIT (+ NOTICE), and every head's training data
(RAID MIT; OpenFake CC BY-NC 4.0; GenVideo MIT; GenBuster MIT; In-the-Wild Apache-2.0 / original CC BY-SA 4.0;
garystafford CC BY 4.0). No ODbL data is used. Tesseract Apache-2.0 from its installed LICENSE.

Open points:
- **No LICENSE file in the repo**: choose one for the LiveLens code before sharing.
- **OpenFake is non-commercial (CC BY-NC 4.0)**: `image_head.pt` should only be shared non-commercially. Stated
  at the top of THIRD_PARTY.md.
- Tesseract's DLL licences and the Python/torch/CUDA library licences are listed from memory, marked NOT VERIFIED.
- The v1 fallback models (sdxl-detector CC BY-NC 3.0, chatgpt-detector-roberta no licence) are not in the build
  (`livelens.spec` ships only the heads, the three `-slim` encoders and AASIST); if a head is missing the app would
  download them from Hugging Face at runtime.

## Not covered

- No code signing: SmartScreen will show "Windows protected your PC" on download. Signing needs a certificate.
- The script was written without ISCC available, so it has not been compiled yet.
- The installer does not delete files the app creates at runtime outside `{app}` (if any).
