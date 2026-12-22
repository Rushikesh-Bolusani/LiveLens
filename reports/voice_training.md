# Voice detector training report

Frozen wav2vec2 XLS-R 300M (1a640f32) + trained head (`voice_ssl.py`). One 4 s window per clip, loudness-normalised. Splits are group-disjoint (itw: speaker, gary: source video / TTS script). '+aug' = trained on clean clips plus one simulated playback-chain copy of each (EQ, resampling, low-pass, compression, noise). 'Real loopback' = held-out test clips played through this laptop's speakers and recorded back, the path the app uses. Threshold 0.5 for FPR/FNR; EER is threshold-free.

| Model | Test set | n | AUC | EER | FPR (real called AI) | FNR (AI missed) |
|---|---|---|---|---|---|---|
| +aug | cross: train itw -> all of gary | 1866 (933 AI) | 0.889 | 18.2% | 3.1% | 79.1% |
| +aug | cross: train gary -> all of itw | 31777 (11816 AI) | 0.776 | 27.0% | 6.4% | 69.5% |
| clean | held-out itw | 737 (449 AI) | 0.999 | 2.1% | 0.0% | 23.2% |
| clean | held-out gary | 715 (276 AI) | 0.996 | 1.8% | 4.8% | 0.0% |
| clean | held-out, simulated playback chain | 1452 (725 AI) | 0.988 | 5.4% | 2.5% | 18.2% |
| clean | **real loopback** (Speakers (2- Realtek(R) Audio)) | 300 (150 AI) | 0.693 | 36.7% | 2.0% | 88.0% |
| +aug | held-out itw | 737 (449 AI) | 0.996 | 1.4% | 0.3% | 27.8% |
| +aug | held-out gary | 715 (276 AI) | 0.999 | 0.7% | 2.7% | 0.0% |
| +aug | held-out, simulated playback chain | 1452 (725 AI) | 0.989 | 5.8% | 2.2% | 17.4% |
| +aug | **real loopback** (Speakers (2- Realtek(R) Audio)) | 300 (150 AI) | 0.685 | 36.0% | 14.7% | 65.3% |

Shipped model: **+aug** (dev EER 2.5%). Clips train/dev/test: 31596/595/1452.

## Shipped model, held-out test, per source (share called AI at 0.5)

| Source | n | called AI |
|---|---|---|
| el | 32 | 100.0% |
| hg | 12 | 100.0% |
| hu | 8 | 100.0% |
| itw-bona-fide | 288 | 0.3% |
| itw-spoof | 449 | 72.2% |
| lv | 53 | 100.0% |
| po | 84 | 100.0% |
| sp | 87 | 100.0% |
| yt | 439 | 2.7% |

Layer weights (top 5): L4 0.11, L5 0.11, L3 0.10, L6 0.08, L1 0.08
