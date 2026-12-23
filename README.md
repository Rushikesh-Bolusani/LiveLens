# LiveLens

**Circle anything on your screen to check whether AI made it.** Text, images, video and audio are checked live and
locally on your laptop. Nothing is uploaded and nothing is saved.

A GRIET Data Science project by Bolusani Rushikesh.

![Circle to check](docs/circle_drawing.png)

## How it works
1. Press **Ctrl+Alt+L**, or click the floating **Circle to check** pill. The screen freezes.
2. Circle or tap what you want checked. Drag the white corner brackets or any edge of the box to adjust the area;
   it re-checks when you let go. Auto mode picks for you: moving pixels are **video**, readable text is **text**
   (under 40 words it says so rather than guessing), anything else is an **image**. You can also pick
   **Text / Image / Video / Audio** yourself.
3. You get an AI-likelihood score and a verdict: **Likely AI / Uncertain / Likely human**.
4. **Watch live** (text, image), **Watch & listen live** (video) or **Listen live** (audio) keeps checking every
   1.5 s in a small floating capsule with a score-over-time graph.

Audio needs no circle: use **Check what's playing** in the hint. LiveLens listens to whatever is playing
(system loopback) and shows the spectrogram of what it heard.

Video and audio checks stop as soon as the answer is clear instead of running for a fixed time: audio usually after
its first 4 s, video after about 5 s (a frame a second, plus the first 4 s of sound to hear whether there is speech);
unclear cases keep going, up to 8 s of video or 20 s of sound. The stopping rule was chosen on dev data and gave the
same error rate as using every frame / window on held-out tests ([reports/early_stop.md](reports/early_stop.md)).
The video keeps playing inside the circle while it is checked (the overlay is hidden from screen capture, so LiveLens
sees the real video under it). Muting your PC does not stop it, because Windows hands it
the sound before volume and mute are applied. Muting the video player does.

| Audio check | Result |
|---|---|
| ![Listening](docs/audio_listening.png) | ![Audio result](docs/audio_result.png) |

## Models (v2, 23 Dec 2026; pinned commits and details in [docs/model_cards.md](docs/model_cards.md))
v2 = a large frozen pretrained encoder plus a small head trained here on internet data. If a head file is missing,
the app falls back to the v1 model.

| Mode | Model (v2) | Trained on | Licence (data) | Fallback (v1) |
|---|---|---|---|---|
| Text | RoBERTa-large (frozen) + head `models/text_head.pt`, after Tesseract OCR | RAID (MIT) | MIT | chatgpt-detector-roberta (HC3) |
| Image | CLIP ViT-L/14 (frozen) + head `models/image_head.pt` | OpenFake (CC BY-NC 4.0) | non-commercial | Organika/sdxl-detector |
| Video | CLIP ViT-L/14 (frozen) + head `models/frame_head.pt` (UnivFD recipe) | GenVideo (MIT) + GenBuster-Bench `id` (MIT) | MIT | image model on the frame |
| Audio | wav2vec2 XLS-R 300M (frozen) + head `models/voice_head.pt` | In-the-Wild (Apache-2.0) + garystafford (CC BY 4.0) + this laptop's speaker recordings | Apache-2.0 / CC BY 4.0 | AASIST-L |

## Honest status: read before trusting a score (numbers as of 23 Dec; full tables in `reports/`)
- **Text** ([report](reports/text_training.md)): AUC 0.98 on held-out RAID, 0.975 after real Tesseract OCR, 0.97 on
  2024 GPT-4o / Llama-3 text it never saw (the v1 model: 0.71 / 0.69 / 0.80). Weak on the newest models (it caught
  1 of 12 Claude Opus 5 passages) and on homoglyph tricks; about 1 in 9 human passages from new sources is called AI.
  Very famous text can look AI-written to it: the opening of *A Tale of Two Cities* scored 92% AI in an app test.
- **Image** ([report](reports/image_training.md)): AUC 0.95 on unseen 2025-26 generators (gpt-image-2, Midjourney 7,
  ...) at screenshot quality, false positives 11% (v1: 0.73, 37%). Weak: high-resolution real photos (29% called AI)
  and old GAN images.
- **Video** ([report](reports/video_training.md)): real videos called AI 4.4%; never-seen generators caught 98-100%
  (Sora, Kling, Luma, Gen-3, Pika, Vidu) and 60-93% for the newest (Sora 2, Veo 3.1, Seedance 2.0). Real stage
  footage (a TED talk) can still score high on single frames.
- **Audio** ([report](reports/voice_training.md)): on clean held-out audio AUC is 0.99+, and the real TED talk that the
  old model called 92-100% AI scores 0.2-2%. Through this laptop's speakers (Windows **Audio Enhancements off**,
  recorded back the way the app hears sound), on 300 fresh held-out clips: AUC 0.991, 2% of real voices called AI,
  16% of AI voices missed. Validated on this one laptop only: other speakers or audio effects may shift the scores.
  If audio results look wrong, turn off Audio Enhancements for your speakers (Settings > System > Sound > Speakers).
- Video verdicts combine the frame score with the audio score.
- The training numbers above come from Rushi's chat instruction to "train, test from the internet". The formal
  evaluation (Gate A, below) has **not** been run, and thresholds and the 40-60% "Uncertain" band are still untuned.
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
(~1.2 GB) download from Hugging Face on first use. The **first audio check downloads ~1.2 GB** (wav2vec2) and the
**first video check ~1.7 GB** (CLIP) into `ll/models/` (git-ignored); later checks are offline. An NVIDIA GPU is used if
present; CPU works, more slowly. Audio is captured at the device's native 48 kHz and resampled to 16 kHz.

## Training (needs the data in `D:\Downloads\LiveLens_app_v2\train_data`, not in git)
```
python tools/train_voice.py extract      # encoder features, once (GPU ~10 min)
python tools/record_loopback.py          # play 300 held-out clips through the speakers, record back (real time, test only)
python tools/record_loopback.py train 1600   # same for training clips
python tools/train_voice.py train        # experiments + reports/voice_training.md, saves models/voice_head.pt
python tools/train_video.py extract
python tools/train_video.py train        # reports/video_training.md, saves models/frame_head.pt
```
`tools/train_image.py` and `tools/train_text.py` work the same way (see the top of each file). Splits are
group-disjoint (by speaker, source video, prompt or source text), so no voice or video is in both train and test.
`record_loopback.py` plays sound out loud: don't run it while using the PC.

## Evaluation (Gate A)
`evaluate.py`, `metrics.py` (AUC, EER, FPR, bootstrap CI) and `calibrate.py` are ready. Every evaluation script calls
`require_approval()` first and refuses to run until the dataset is approved by its owner:
```
python tools/approve_dataset.py
```
Candidate datasets and why they were picked: [docs/datasets.md](docs/datasets.md). The rules on contamination (never
test a model on its own training data) are in the model cards.

## Code map
| File | What |
|---|---|
| `app.py` | Windows app: pywebview windows, capture, hotkey, live loop |
| `ui/` | HTML/CSS interface (overlay, live capsule, launcher) and its design system `DESIGN.md` |
| `circle.py` | Gesture-to-region, auto mode, result formatting (pure, tested) |
| `livelens.py` | Engine: capture -> score -> smoothed verdict; no window code |
| `voice_ssl.py`, `frame_ssl.py` | v2 audio and video detectors (frozen encoder + trained head) |
| `image_ssl.py`, `text_ssl.py` | v2 image and text detectors (used when their heads exist) |
| `scoring.py`, `voice.py`, `video.py`, `fusion.py`, `heatmap.py` | v1 detectors and helpers |
| `capture.py`, `audio_capture.py` | Screen grab (mss) and loopback audio (soundcard) |
| `tools/train_*.py`, `tools/record_loopback.py` | Training and real-speaker recording scripts |
| `models/*.pt` | Small trained heads (in git); encoders download next to them (git-ignored) |
| `evaluate.py`, `metrics.py`, `calibrate.py`, `dataset.py` | Evaluation pipeline behind the dataset gate |

Third-party: `third_party/aasist` is from clovaai/aasist (MIT, NAVER Corp); see its LICENSE and NOTICE.

## License

LiveLens code: [MIT](LICENSE), Copyright (c) 2026 Bolusani Rushikesh. Models and training data keep their own
licences, listed in [packaging/THIRD_PARTY.md](packaging/THIRD_PARTY.md). The image head (`models/image_head.pt`) was
trained on OpenFake (CC BY-NC 4.0), so builds that include it are for non-commercial use.
