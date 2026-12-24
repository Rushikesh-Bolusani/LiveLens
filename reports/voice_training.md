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

## Round 3 (2026-12-24): speaker-enhancement robustness + recent TTS

Asked for by Rushi on 2026-12-24 ("the video and audios are not soo accurate train it first"). Code: `tools/train_voice_r3.py`, data: `tools/fetch_voice_r3.py`. Nothing was recorded or played on the user's PC. `enhance()` simulates the driver chain at 48 kHz (lossy codec, bass / presence / treble EQ, virtual surround, room reverb, loudness equalisation (AGC), limiter, clipping, noise) and the app's 48->16 kHz resampling; every training clip gets one random copy, real and AI alike. 'enh A/B' = two FIXED presets applied offline to the real loopback TEST recordings (made with enhancements off) to stand in for enhancements on: same effect family as training, so this is optimistic about the real Realtek chain, which could not be measured. Splits are group-disjoint (speaker / voice / video); F5-TTS and MaskGCT are whole systems never trained on ('unseen'). Scores are on the app's scale (calibrated threshold moved to 0.5). FPR 0.6 = real voices shown 'Likely AI' (the app's band and early-stop level).

Choice on DEV only: mean of the real-chain dev EER (clean + one random enhancement copy, 134 clips) and the ordinary dev EER (clean + enhanced, 1710 clips): **r3 (real-chain x4)** (r3 (real-chain x2): 0.0% / 3.5%, r3 (real-chain x4): 0.0% / 3.4%). Thresholds: before (shipped) 0.500, r3 (real-chain x2) 0.500, r3 (real-chain x4) 0.500.

| Model | Test set | n | AUC [95% CI, by group] | EER | FPR 0.5 | FPR 0.6 (Likely AI) | FNR 0.5 |
|---|---|---|---|---|---|---|---|
| before (shipped) | **real loopback TEST** | 300 (150 AI) | 0.989 [0.976-1.000] | 4.7% | 1.3% | 1.3% | 18.0% |
| before (shipped) | **real loopback TEST 2** | 300 (150 AI) | 0.991 [0.969-1.000] | 4.7% | 2.0% | 2.0% | 16.0% |
| before (shipped) | **real loopback TEST**, enh A: bass boost + loudness EQ + virtual surround | 300 (150 AI) | 0.936 [0.870-0.985] | 12.7% | 0.0% | 0.0% | 42.0% |
| before (shipped) | **real loopback TEST 2**, enh A: bass boost + loudness EQ + virtual surround | 300 (150 AI) | 0.976 [0.951-0.997] | 7.3% | 0.7% | 0.7% | 28.0% |
| before (shipped) | **real loopback TEST**, enh B: loudness EQ + presence + limiter + Opus | 300 (150 AI) | 0.984 [0.965-0.999] | 7.3% | 0.0% | 0.0% | 36.7% |
| before (shipped) | **real loopback TEST 2**, enh B: loudness EQ + presence + limiter + Opus | 300 (150 AI) | 0.991 [0.976-1.000] | 6.0% | 0.0% | 0.0% | 23.3% |
| before (shipped) | held-out itw | 737 (449 AI) | 0.999 [0.998-1.000] | 1.6% | 0.0% | 0.0% | 20.0% |
| before (shipped) | held-out itw, simulated chain | 737 (449 AI) | 0.995 [0.982-1.000] | 3.8% | 0.0% | 0.0% | 22.9% |
| before (shipped) | held-out gary | 715 (276 AI) | 0.995 [0.990-1.000] | 1.1% | 6.8% | 6.4% | 0.0% |
| before (shipped) | held-out gary, simulated chain | 715 (276 AI) | 0.975 [0.958-0.990] | 9.1% | 5.5% | 5.2% | 11.6% |
| before (shipped) | held-out asph | 291 (112 AI) | 0.710 [0.655-0.776] | 37.5% | 26.3% | 25.7% | 49.1% |
| before (shipped) | held-out asph, simulated chain | 291 (112 AI) | 0.688 [0.632-0.750] | 38.4% | 14.5% | 12.3% | 63.4% |
| before (shipped) | held-out asv5 | 1594 (1257 AI) | 0.890 [0.862-0.918] | 18.7% | 53.4% | 51.0% | 1.7% |
| before (shipped) | held-out asv5, simulated chain | 1594 (1257 AI) | 0.843 [0.817-0.867] | 23.9% | 33.8% | 31.5% | 12.8% |
| before (shipped) | held-out el4 | 321 (321 AI) | - | - | - | - | 32.4% |
| before (shipped) | held-out el4, simulated chain | 321 (321 AI) | - | - | - | - | 62.0% |
| before (shipped) | held-out elacc | 24 (24 AI) | - | - | - | - | 0.0% |
| before (shipped) | held-out elacc, simulated chain | 24 (24 AI) | - | - | - | - | 20.8% |
| before (shipped) | held-out eluk | 286 (286 AI) | - | - | - | - | 100.0% |
| before (shipped) | held-out eluk, simulated chain | 286 (286 AI) | - | - | - | - | 97.2% |
| before (shipped) | **unseen systems vs held-out real (asph+asv5)** | 716 (200 AI) | 0.691 [0.598-0.780] | 39.0% | 44.0% | 42.2% | 30.5% |
| before (shipped) | unseen systems vs held-out real, simulated chain | 716 (200 AI) | 0.679 [0.605-0.751] | 37.5% | 27.1% | 24.8% | 50.0% |
| r3 (real-chain x4) | **real loopback TEST** | 300 (150 AI) | 0.987 [0.972-1.000] | 3.3% | 1.3% | 1.3% | 14.7% |
| r3 (real-chain x4) | **real loopback TEST 2** | 300 (150 AI) | 0.991 [0.969-1.000] | 5.3% | 2.7% | 2.0% | 16.7% |
| r3 (real-chain x4) | **real loopback TEST**, enh A: bass boost + loudness EQ + virtual surround | 300 (150 AI) | 0.971 [0.923-1.000] | 9.3% | 2.0% | 1.3% | 16.0% |
| r3 (real-chain x4) | **real loopback TEST 2**, enh A: bass boost + loudness EQ + virtual surround | 300 (150 AI) | 0.979 [0.947-1.000] | 8.7% | 4.7% | 3.3% | 16.0% |
| r3 (real-chain x4) | **real loopback TEST**, enh B: loudness EQ + presence + limiter + Opus | 300 (150 AI) | 0.980 [0.954-1.000] | 6.7% | 2.0% | 2.0% | 14.0% |
| r3 (real-chain x4) | **real loopback TEST 2**, enh B: loudness EQ + presence + limiter + Opus | 300 (150 AI) | 0.984 [0.956-1.000] | 6.7% | 4.0% | 4.0% | 13.3% |
| r3 (real-chain x4) | held-out itw | 737 (449 AI) | 0.999 [0.997-1.000] | 1.7% | 0.0% | 0.0% | 10.2% |
| r3 (real-chain x4) | held-out itw, simulated chain | 737 (449 AI) | 0.994 [0.986-1.000] | 3.1% | 0.0% | 0.0% | 14.7% |
| r3 (real-chain x4) | held-out gary | 715 (276 AI) | 0.997 [0.993-1.000] | 2.2% | 4.1% | 3.9% | 0.7% |
| r3 (real-chain x4) | held-out gary, simulated chain | 715 (276 AI) | 0.996 [0.990-1.000] | 2.5% | 5.2% | 4.6% | 1.1% |
| r3 (real-chain x4) | held-out asph | 291 (112 AI) | 1.000 [1.000-1.000] | 0.6% | 1.1% | 0.6% | 0.0% |
| r3 (real-chain x4) | held-out asph, simulated chain | 291 (112 AI) | 0.998 [0.994-1.000] | 3.4% | 3.4% | 3.4% | 1.8% |
| r3 (real-chain x4) | held-out asv5 | 1594 (1257 AI) | 0.999 [0.998-1.000] | 1.5% | 3.9% | 3.3% | 0.7% |
| r3 (real-chain x4) | held-out asv5, simulated chain | 1594 (1257 AI) | 0.993 [0.990-0.996] | 4.5% | 11.0% | 9.8% | 1.4% |
| r3 (real-chain x4) | held-out el4 | 321 (321 AI) | - | - | - | - | 0.0% |
| r3 (real-chain x4) | held-out el4, simulated chain | 321 (321 AI) | - | - | - | - | 0.0% |
| r3 (real-chain x4) | held-out elacc | 24 (24 AI) | - | - | - | - | 0.0% |
| r3 (real-chain x4) | held-out elacc, simulated chain | 24 (24 AI) | - | - | - | - | 0.0% |
| r3 (real-chain x4) | held-out eluk | 286 (286 AI) | - | - | - | - | 0.0% |
| r3 (real-chain x4) | held-out eluk, simulated chain | 286 (286 AI) | - | - | - | - | 0.0% |
| r3 (real-chain x4) | **unseen systems vs held-out real (asph+asv5)** | 716 (200 AI) | 0.959 [0.945-0.972] | 9.5% | 2.9% | 2.3% | 36.0% |
| r3 (real-chain x4) | unseen systems vs held-out real, simulated chain | 716 (200 AI) | 0.883 [0.841-0.919] | 18.5% | 8.3% | 7.6% | 41.0% |

Per system, held-out + unseen clips: share called AI at 0.5 (clean / simulated chain)

| System | split | n | before | after |
|---|---|---|---|---|
| asph-common_voice | test | 27 | 44.4% / 40.7% | 7.4% / 3.7% |
| asph-crema_d | test | 11 | 18.2% / 9.1% | 0.0% / 0.0% |
| asph-csm_clone | test | 56 | 21.4% / 12.5% | 100.0% / 98.2% |
| asph-librispeech | test | 67 | 46.3% / 20.9% | 0.0% / 6.0% |
| asph-peoples_speech | test | 74 | 2.7% / 0.0% | 0.0% / 1.4% |
| asph-voice_clone | test | 56 | 80.4% / 60.7% | 100.0% / 98.2% |
| asv5-A17 | test | 85 | 91.8% / 78.8% | 96.5% / 100.0% |
| asv5-A18 | test | 75 | 97.3% / 89.3% | 100.0% / 100.0% |
| asv5-A19 | test | 62 | 96.8% / 69.4% | 100.0% / 98.4% |
| asv5-A20 | test | 70 | 100.0% / 94.3% | 100.0% / 100.0% |
| asv5-A21 | test | 109 | 100.0% / 96.3% | 100.0% / 100.0% |
| asv5-A22 | test | 90 | 98.9% / 78.9% | 100.0% / 97.8% |
| asv5-A23 | test | 77 | 100.0% / 100.0% | 100.0% / 100.0% |
| asv5-A24 | test | 72 | 98.6% / 87.5% | 100.0% / 100.0% |
| asv5-A25 | test | 75 | 100.0% / 92.0% | 100.0% / 96.0% |
| asv5-A26 | test | 99 | 99.0% / 81.8% | 99.0% / 96.0% |
| asv5-A27 | test | 85 | 98.8% / 87.1% | 100.0% / 100.0% |
| asv5-A28 | test | 79 | 94.9% / 74.7% | 93.7% / 91.1% |
| asv5-A29 | test | 86 | 100.0% / 93.0% | 100.0% / 100.0% |
| asv5-A30 | test | 62 | 100.0% / 96.8% | 100.0% / 100.0% |
| asv5-A31 | test | 65 | 100.0% / 87.7% | 100.0% / 100.0% |
| asv5-A32 | test | 66 | 97.0% / 86.4% | 100.0% / 100.0% |
| asv5-bonafide | test | 337 | 53.4% / 33.8% | 3.9% / 11.0% |
| el | test | 32 | 100.0% / 84.4% | 100.0% / 100.0% |
| elevenlabs-accent | test | 24 | 100.0% / 79.2% | 100.0% / 100.0% |
| elevenlabs-uk | test | 286 | 0.0% / 2.8% | 100.0% / 100.0% |
| elevenlabs-v4 | test | 321 | 67.6% / 38.0% | 100.0% / 100.0% |
| f5tts | unseen | 100 | 82.0% / 62.0% | 66.0% / 68.0% |
| hg | test | 12 | 100.0% / 91.7% | 100.0% / 100.0% |
| hu | test | 8 | 100.0% / 100.0% | 75.0% / 75.0% |
| itw-bona-fide | test | 288 | 0.0% / 0.0% | 0.0% / 0.0% |
| itw-spoof | test | 449 | 80.0% / 77.1% | 89.8% / 85.3% |
| lv | test | 53 | 100.0% / 92.5% | 100.0% / 98.1% |
| maskgct | unseen | 100 | 57.0% / 38.0% | 62.0% / 50.0% |
| po | test | 84 | 100.0% / 88.1% | 100.0% / 100.0% |
| sp | test | 87 | 100.0% / 86.2% | 100.0% / 100.0% |
| yt | test | 439 | 6.8% / 5.5% | 4.1% / 5.2% |

Clips (real / AI) per source: itw 19961/11816, gary 933/933, asph 885/611, asv5 1417/5391, el4 0/1280, elacc 0/180, eluk 0/1388, f5mg 0/200. Train rows 15188 (+ the same in enhanced copies; itw and ASVspoof 5 spoofs subsampled to 30%; + 2199 real-chain rows), dev 855, test+unseen 4168.

### Decision and honest reading (round 3)

**Shipped: `models/voice_head.pt` is now the round-3 head (r3, real-chain x4, threshold 0.5).** The round-1 head is in git history.

- Real speaker chain, enhancements off (the only real recordings): unchanged within noise. TEST EER 4.7% -> 3.3%,
  TEST 2 4.7% -> 5.3%; real voices shown "Likely AI" 1.3% / 2.0% before and after.
- Enhancements simulated on those recordings: AI voices missed fall from 23-42% to 13-16%; AUC rises on the hardest
  preset (0.936 -> 0.971). The cost: real voices shown "Likely AI" go from 0-0.7% to 1.3-4.0% (2-6 of 150), and EER
  is mixed (better on 2 of 4 sets, worse on 2, all inside the CIs).
- Real speech from other sources is where the old head failed: it called 51% of ASVspoof 5 audiobook speech and
  26% of Asphalon real speech (LibriSpeech, Common Voice) "Likely AI"; round 3: 3.3% and 0.6%.
- New systems: ElevenLabs v4 missed 32% -> 0%; unseen F5-TTS + MaskGCT vs held-out real speech AUC 0.69 -> 0.96,
  but F5-TTS recall at 0.5 dropped 82% -> 66% (the old head's 82% came with flagging half of real audiobooks).
  The ElevenLabs Ukrainian set is one voice split by file, so its 0% miss is the same voice, not a new one.
- Not measured: the real Realtek enhancement chain (no recording was made, as instructed). The 'enh A/B' rows use
  the same effect family as training and are optimistic. The real-chain dev set (134 clips) had 0% EER for both
  candidates, so the choice came down to the ordinary dev EER (3.4% vs 3.5%).
- Not fetched (connection ~1-2 MB/s, shared): CosyVoice, Hailuo, Kokoro, OpenAI TTS, XTTS, Fish Speech, Sesame
  beyond Asphalon's CSM clones. MLAAD was skipped (CC BY-NC 4.0).
