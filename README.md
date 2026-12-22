# LiveLens

**Circle anything on your screen to check whether AI made it.** Text, images, video and audio are checked live and
locally on your laptop. Nothing is uploaded and nothing is saved.

A GRIET Data Science project by Bolusani Rushikesh.

![Circle to check](docs/circle_drawing.png)

## How it works
1. Press **Ctrl+Alt+L**, or click the floating **Circle to check** pill. The screen freezes.
2. Circle or tap what you want checked. Auto mode picks text or image for you; you can also pick
   **Text / Image / Video / Audio** yourself.
3. You get an AI-likelihood score and a verdict: **Likely AI / Uncertain / Likely human**.
4. **Watch live** (text, image), **Watch & listen live** (video) or **Listen live** (audio) keeps checking every
   1.5 s in a small floating capsule with a score-over-time graph.

Audio needs no circle: use **Check what's playing** in the hint. LiveLens records 4 s of whatever is playing
(system loopback) and shows the spectrogram of what it heard. Muting your PC does not stop it, because Windows hands it
the sound before volume and mute are applied. Muting the video player does.

| Audio check | Result |
|---|---|
| ![Listening](docs/audio_listening.png) | ![Audio result](docs/audio_result.png) |

## Models (all pinned to exact commits, details in [docs/model_cards.md](docs/model_cards.md))
| Mode | Model | Licence |
|---|---|---|
| Image | Organika/sdxl-detector (Swin) | CC BY-NC 3.0 |
| Text | Hello-SimpleAI/chatgpt-detector-roberta, after Tesseract OCR | none stated: coursework use only |
| Audio | AASIST-L (clovaai/aasist), weights bundled in `third_party/aasist` | MIT |
| Video | image model on the frame (+ audio, see below) | - |

## Honest status: read before trusting a score
- **No detector has been evaluated yet.** Accuracy, thresholds and the 40-60% "Uncertain" band are untuned
  placeholders. Evaluation waits on dataset approval (Gate A, below).
- **Audio gives no verdict.** On a real TED talk played from YouTube, AASIST scored the real human speaker 92-100%
  "AI" over 9 clips, and its score changes with playback volume. It was trained on clean studio audio (ASVspoof 2019),
  and it does not carry over to real-world speech. So audio shows the raw score marked **Uncertain**, and video is judged on
  the frame only (the voice score is shown but not counted). This changes only after evaluation on real-world speech.
- The text model only saw ChatGPT answers from December 2022; newer chatbots and paraphrased text will fool it.
- Protected video (Netflix and similar) captures as black; LiveLens then refuses to judge.
- These are estimates, not proof. Never use them to accuse a person.

## Run (Windows 11)
```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python app.py
```
Text mode needs the Tesseract OCR program (`winget install UB-Mannheim.TesseractOCR`). The image and text models
(~1.2 GB) download from Hugging Face on first use. An NVIDIA GPU is used if present; CPU works, more slowly.

## Evaluation (Gate A)
`evaluate.py`, `metrics.py` (AUC, EER, FPR, bootstrap CI) and `calibrate.py` are ready. Every evaluation script calls
`require_approval()` first and refuses to run until the dataset is approved by its owner:
```
python tools/approve_dataset.py
```
Candidate datasets (RAID text, OpenFake images, In-the-Wild voice) and why they were picked:
[docs/datasets.md](docs/datasets.md). The rules on contamination (never test a model on its own training data) are in
the model cards.

## Code map
| File | What |
|---|---|
| `app.py` | Windows app: pywebview windows, capture, hotkey, live loop |
| `ui/` | HTML/CSS interface (overlay, live capsule, launcher) and its design system `DESIGN.md` |
| `circle.py` | Gesture-to-region, auto mode, result formatting (pure, tested) |
| `livelens.py` | Engine: capture -> score -> smoothed verdict; no window code |
| `scoring.py`, `voice.py`, `video.py`, `fusion.py`, `heatmap.py` | Detectors and helpers |
| `capture.py`, `audio_capture.py` | Screen grab (mss) and loopback audio (soundcard) |
| `evaluate.py`, `metrics.py`, `calibrate.py`, `dataset.py` | Evaluation pipeline behind the dataset gate |

Third-party: `third_party/aasist` is from clovaai/aasist (MIT, NAVER Corp); see its LICENSE and NOTICE.
