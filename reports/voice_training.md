# Voice detector training report

Frozen wav2vec2 XLS-R 300M (1a640f32) + trained head (`voice_ssl.py`). One 4 s window per clip, loudness-normalised. Splits are group-disjoint (itw: speaker, gary: source video / TTS script). '+aug' = trained on clean clips plus one simulated playback-chain copy of each (EQ, resampling, low-pass, compression, noise). 'Real loopback' = held-out test clips played through this laptop's speakers and recorded back, the path the app uses ('+real-chain' also trains on such recordings of TRAIN-split clips, 4x weighted; the shipped model is chosen by EER on a real-chain DEV set, ties broken by fewer real voices called AI there). All real-speaker sets were recorded with Windows Audio Enhancements off and a silence check before every clip; the 22-23 Dec sets had a forgotten YouTube tab mixed in and are not used. Threshold 0.5 for FPR/FNR; EER is threshold-free.

| Model | Test set | n | AUC [95% CI, by group] | EER | FPR (real called AI) | FNR (AI missed) |
|---|---|---|---|---|---|---|
| +aug | cross: train itw -> all of gary | 1866 (933 AI) | 0.874 [0.795-0.930] | 18.6% | 2.1% | 86.9% |
| +aug | cross: train gary -> all of itw | 31777 (11816 AI) | 0.782 [0.694-0.854] | 26.5% | 6.3% | 69.4% |
| clean | held-out itw | 737 (449 AI) | 0.998 [0.997-1.000] | 2.1% | 0.0% | 21.6% |
| clean | held-out gary | 715 (276 AI) | 0.998 [0.996-1.000] | 1.6% | 6.2% | 0.0% |
| clean | held-out, simulated playback chain | 1452 (725 AI) | 0.989 [0.969-1.000] | 5.8% | 2.3% | 17.9% |
| clean | real loopback DEV (model choice) | 67 (15 AI) | 1.000 [1.000-1.000] | 0.0% | 5.8% | 0.0% |
| clean | **real loopback TEST** (Speakers (2- Realtek(R) Audio)) | 300 (150 AI) | 0.967 [0.925-0.999] | 10.7% | 21.3% | 4.0% |
| clean | **real loopback TEST 2** (fresh clips, recorded after the choice) | 300 (150 AI) | 0.981 [0.954-1.000] | 7.3% | 13.3% | 4.0% |
| +aug | held-out itw | 737 (449 AI) | 0.998 [0.994-1.000] | 1.4% | 0.0% | 21.2% |
| +aug | held-out gary | 715 (276 AI) | 0.998 [0.992-1.000] | 1.4% | 4.3% | 0.0% |
| +aug | held-out, simulated playback chain | 1452 (725 AI) | 0.989 [0.968-1.000] | 5.5% | 3.0% | 13.9% |
| +aug | real loopback DEV (model choice) | 67 (15 AI) | 1.000 [1.000-1.000] | 0.0% | 17.3% | 0.0% |
| +aug | **real loopback TEST** (Speakers (2- Realtek(R) Audio)) | 300 (150 AI) | 0.986 [0.966-1.000] | 7.3% | 25.3% | 0.0% |
| +aug | **real loopback TEST 2** (fresh clips, recorded after the choice) | 300 (150 AI) | 0.994 [0.983-1.000] | 4.7% | 19.3% | 0.0% |
| +aug+real-chain | held-out itw | 737 (449 AI) | 0.999 [0.998-1.000] | 1.6% | 0.0% | 20.0% |
| +aug+real-chain | held-out gary | 715 (276 AI) | 0.995 [0.990-1.000] | 1.1% | 6.8% | 0.0% |
| +aug+real-chain | held-out, simulated playback chain | 1452 (725 AI) | 0.989 [0.965-1.000] | 6.1% | 4.3% | 12.4% |
| +aug+real-chain | real loopback DEV (model choice) | 67 (15 AI) | 1.000 [1.000-1.000] | 0.0% | 0.0% | 0.0% |
| +aug+real-chain | **real loopback TEST** (Speakers (2- Realtek(R) Audio)) | 300 (150 AI) | 0.989 [0.975-1.000] | 4.7% | 1.3% | 18.0% |
| +aug+real-chain | **real loopback TEST 2** (fresh clips, recorded after the choice) | 300 (150 AI) | 0.991 [0.969-1.000] | 4.7% | 2.0% | 16.0% |

Threshold 0.500 (real-speaker dev: <= 5% of real voices called AI).
Real-speaker TEST at that threshold: real called AI 1.3%, AI missed 18.0%.

Shipped model: **+aug+real-chain** (dev EER 2.0%). Clips train/dev/test: 31596/595/1452.

## Shipped model, held-out test, per source (share called AI at 0.5)

| Source | n | called AI |
|---|---|---|
| el | 32 | 100.0% |
| hg | 12 | 100.0% |
| hu | 8 | 100.0% |
| itw-bona-fide | 288 | 0.0% |
| itw-spoof | 449 | 80.0% |
| lv | 53 | 100.0% |
| po | 84 | 100.0% |
| sp | 87 | 100.0% |
| yt | 439 | 6.8% |

Layer weights (top 5): L5 0.12, L4 0.11, L3 0.10, L1 0.09, L6 0.08
