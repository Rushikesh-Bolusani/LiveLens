# Overnight log, 22 Dec 2026 (Claude, while Rushi slept)

Rushi said: take the best decisions, don't ask. Every decision is listed here so you can undo any of them.
Stopped at **Gate A**: only you can approve the dataset (Rule 1). Nothing was evaluated.

## Your next 3 actions (in this order)
1. **Free space on C:** (only ~1 GB free). Windows can become unstable. The CUDA torch install first failed with
   "no space left on device" because of this. LiveLens' own files are on D:, but the 3 detector models (~1.2 GB) are
   in `C:\Users\rushi\.cache\huggingface` (they could not be moved safely, see Mistakes).
2. **Review Gate A**: open `reports/dataset_report.md` and the contact sheets in `reports/previews/`, read
   `docs/datasets.md`, listen to a few files in `data/raw/voice/`. If happy: `python tools/approve_dataset.py`.
3. **Try the app**: `cd ll` then `.venv\Scripts\python app.py`.

## Decisions taken for you
| Decision | Why | Undo |
|---|---|---|
| Python 3.14 venv in `ll/.venv` | your choice; everything installed fine | - |
| Installed Tesseract 5.4 (winget) | your choice; text mode needs it | uninstall from Settings |
| GPU torch 2.14.1+cu130 (RTX 4060 works) | text check ~0.4 s, image ~40 ms | `pip install torch --index-url .../cpu` |
| Downloaded text model (502 MB) + both image models (~350 MB each) | text mode needs it; image comparison on dev | delete from HF cache |
| **App image model = Organika/sdxl-detector**, umm-maybe kept as `image_alt` | umm-maybe's own card says it is outdated and screenshots throw it off | swap in `scoring.py` |
| Models pinned to exact commits | reproducible results | - |
| Picked datasets: RAID (text, MIT), OpenFake (image, CC BY-NC), In-the-Wild (voice, Apache-2.0) | open, licensed, not our models' training data, metadata for leak-free splits | `docs/datasets.md` |
| Fetched 1,200 samples (400 per modality, ~118 MB, `ll/data/`, git-ignored) | Gate A needs real previews | delete `ll/data/` |
| GitHub repo made **public** (you asked) | - | `gh repo edit --visibility private` |
| Data, previews, dataset report **not** pushed | third-party images/text in a public repo is your call, not mine | - |

## Built (all committed and pushed: github.com/Rushikesh-Bolusani/LiveLens)
- `metrics.py`: AUC, EER, FPR at threshold, threshold for target FPR, group bootstrap CI.
- `dataset.py` + `tools/approve_dataset.py`: manifest validation, split leakage, `require_approval()` hash gate.
- `tools/fetch_datasets.py`, `tools/verify_dataset.py`: all 8 checks of plan 6.4 + **trivial-feature AUC** shortcut check.
- `evaluate.py`: dev threshold for 5% FPR, test-once log, CIs, per-generator recall, 10 worst; image conditions
  `original | matched | screen` (plan 7.3). Refuses to run without approval.
- `calibrate.py`: Platt, temperature, ECE, uncertain band from dev.
- App: models load in background (UI never freezes), red errors, limitations text, all-black (DRM) region refused,
  mode-specific "nothing to judge" messages, "video only (no audio)" note, live timeline, voice spectrogram,
  patch heatmap button. `docs/model_cards.md` for every model.

## Rule 7 report: tested / NOT tested / risks
**Tested (real hardware, real models):**
- 35 unit tests pass.
- Screen grab and Tesseract OCR: 28 words read in 0.56 s.
- System-audio loopback: captured a played 440 Hz tone at exactly 440 Hz. Microphone also records.
- Real Tk window, driven by script: no-region message, drag overlay, loading then ON, live verdict, OFF summary,
  for all 4 modes. Voice used a tone played through the speakers; text read a human paragraph shown on screen
  (0% AI); video showed "video only (no audio)" correctly.
- Heatmap popup and spectrogram work live. Screenshots are in `docs/`; `window_timeline.png` used a fake scorer.

**NOT tested:**
- You clicking it yourself: the window was driven by a script, not real mouse clicks.
- Any accuracy number: gated. Video evaluation: no video data (FaceForensics++, Celeb-DF and FakeAVCeleb need your forms).
- W2V2-AASIST (L6): 1.27 GB and no C: space.
- The global hotkey (optional).

**Observed (smoke, n=1 each, NOT accuracy):**
- A screenshot of a desktop UI scored ~0.62 "Likely AI" on **both** image models (false positive).
- A pure tone scored 1.0 on AASIST-L.
- Expect screen capture and calibration to matter a lot.

**Risks found in the data (see the report):**
- Image **resolution shortcut**: height alone gives AUC 0.72 (real median ~450 px, AI 1024 px). Use `--condition matched`.
- Image **content shortcut**: real images are mostly ImageNet animals and objects; AI images are mostly people and
  scenes. A detector can learn "people = AI". Best fix: add real photos of people (own photos, with consent) or a
  prompt-paired set. Your call at Gate A.
- Text: AI texts are longer (words AUC 0.62), and a few AI texts are only 3 words (shown as "too short").
- Voice: fake clips are slightly longer (AUC 0.63).
- In-the-Wild contains public figures only (no private individuals), from a published research set.

## Mistakes I made (and fixed)
- Started two installs or fetches at once twice. Both times I caught it, re-ran, and validated (manifest re-checked: 0 problems).
- Tried to move the HF models to D: to free C:. This cache version shares blobs, so it broke the text model's links.
  Restored, then verified offline: identical score (0.007). Models stay on C:.
- Wrote two wrong hand-computed test values (AUC 6/9 → 7/9). The code was right; the tests were fixed.
