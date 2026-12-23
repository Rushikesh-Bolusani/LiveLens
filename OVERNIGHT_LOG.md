# Overnight log, 22-23 Dec 2026 (second night)

You asked: "train, test from the internet", build working audio and video models first. Gate A is still closed:
`DATASET_APPROVED.txt` was **not** created and `evaluate.py` still refuses to run. Each training script cites your chat
instruction in its header instead.

## Update (23 Dec, afternoon): audio fixed
Rushi spotted YouTube still playing in the in-app browser pane, left over from the TED test. Loopback captures all
system audio, so the overnight speaker recordings had it mixed in (TEST 1: 100% of clips, training: 38%, TEST 2: 67%).
The "unstable speaker chain" conclusion was wrong. Those sets are quarantined in `train_data/contaminated_youtube/`.
The recorder now checks for silence before every clip and refuses to record over other sound. Audio Enhancements for
the speakers were turned off (with Rushi's OK). Clean recordings: 800 training clips, two 300-clip test sets.
The model trained with them scores AUC 0.991 on the fresh test set, 2% of real voices called AI, 16% of AI missed.
Audio verdicts are back on.

## Result (morning of 23 Dec)
All four modes were retrained on internet data and pushed. Text, image and video v2 beat v1 on every test set.
Audio verdicts were withheld at that point (superseded by the update above).

## Your next actions
1. Try the app on a few real and AI videos, images, texts and voices you choose (not the ones used tonight).
2. Gate A is still yours: `python tools/approve_dataset.py` when you are happy with the data.
3. Audio Enhancements for your speakers are now Off (Settings > System > Sound > Speakers). Turn them back on if you
   prefer the sound, but the audio detector was validated with them off.
4. The image sets are non-commercial (CC BY-NC): fine for coursework only.

## Decisions taken for you
| Decision | Why | Undo |
|---|---|---|
| Withheld voice verdicts (old AASIST) | a real TED talk from YouTube scored 92-100% AI, and the score changed with volume | - (superseded below) |
| New voice model: frozen wav2vec2 XLS-R 300M + small head | self-supervised encoders trained on varied real speech carry over to real audio far better | delete `models/voice_head.pt`: app falls back to AASIST and withholds verdicts again |
| Voice data: In-the-Wild (Apache-2.0) + garystafford TTS set (CC BY 4.0), loudness-normalised | real-world speeches plus modern TTS (ElevenLabs, Polly, ...); loudness fix removes the volume dependence | `tools/train_voice.py` |
| Played held-out clips through the real speakers and recorded them back; also recorded training clips to train on | simulated playback was fine (AUC ~0.99) but the real Realtek chain dropped AUC to ~0.69 | delete `train_data/loopback_*` and retrain |
| Voice verdicts withheld again (score shown, "No verdict") | a fresh real-speaker set (TEST 2) gave AUC 0.95-0.96 but 23-55% of real people called AI at 0.5, while TEST 1 gave 0.62-0.90: the speaker chain is unstable | edit `UNVALIDATED` in `livelens.py` |
| Shipped voice head '+aug' (the pre-set dev rule's choice) | the real-chain model looked better on TEST 1, TEST 2 did not confirm it, and choosing on test breaks Rule 3 | `VOICE_SHIP=+aug+real-chain python tools/train_voice.py train` |
| New video-frame model: frozen CLIP ViT-L/14 + head (UnivFD recipe) on GenVideo (MIT, 14,335 videos, 10 generators) | held-out AUC 0.999; 8/10 unseen generators caught 95-100% | delete `models/frame_head.pt`: falls back to the image model |
| Added GenBuster-Bench (MIT) as **test only** | GenVideo generators are 2023-24; real TED frames could score high; this has Sora/Sora 2/Veo 3.1/Kling | - |
| Image v2 (CLIP + head, OpenFake) and text v2 (RoBERTa-large + head, RAID) wired in | beat v1 on every test set | delete `models/image_head.pt` / `text_head.pt`: falls back to v1 |
| GenBuster-Bench `id` added to video training; `ood`/`wild` stay test-only | the GenVideo-only head called 49% of real GenBuster videos AI; with it 4.4% | frame head from commit 2b1f214 |
| Data in `D:\Downloads\LiveLens_app_v2\train_data` (not in git); encoders in `ll/models/` (git-ignored, fetched on first use) | C: has no space; third-party data stays out of the public repo | delete the folders |
| UI fixes: launcher min-size (pywebview default min 200x100), Windows 11 native rounded corners without grey border, listen/watch verbs per medium, audio needs no circle, capture at native 48 kHz | bugs seen tonight; Windows' own 16 kHz conversion is poorer than ours | `git diff` the UI files |

## Tested / NOT tested / risks
**Tested:**
- Voice (as of 23 Dec, see report): held-out AUC 0.996-0.999; real YouTube TED talk 0.2-2% AI; Windows TTS 100% AI;
  real speaker loopback 300 clips: AUC ~0.69 (first run, before training on loopback recordings).
- Video (as of 23 Dec, see report): held-out AUC 0.999 incl. a screen-captured look; leave-one-generator-out caught
  8/10 generators at 95-100% (COG 82%, Latte 68%).

**NOT tested:**
- The formal Gate A evaluation (gated, on purpose).
- Final voice numbers after training on loopback recordings (still running when this was written).
- Video on modern generators (GenBuster) and on many real-world videos; image and text v2 heads.
- Other speakers or headphones: the loopback set is this one laptop's Realtek chain only.

**Risks:**
- Audio through real speakers is the weak point (AUC ~0.69). A verdict shown in the app may be wrong on real playback.
- Video frames of real stage or studio scenes can score high (false positives).
- In-the-Wild deepfakes are older; 22-28% of its held-out fakes are missed at the 0.5 threshold.
- `.gitignore` covers the wav2vec2 and CLIP folders but not `models/roberta-large/` or `models/qwen2.5-0.5b/`
  (text encoders, ~1-1.4 GB each). Check before `git add models`.
- Thresholds (0.5, 40-60% Uncertain band) are untuned.

---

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
