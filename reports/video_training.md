# Video-frame detector training report

Frozen CLIP ViT-L/14 (32bd6428) + trained head (`frame_ssl.py`). 4 frames per video, each also as a 'screen-captured' copy (downscaled to 360-720 px, JPEG q50-90). Video score = mean of its frame scores; the app scores one frame per check, so frame-level rows are the app's number. GenBuster frames come from the first ~2 s (sequential read, for speed). Splits are video-disjoint. GenBuster-Bench 'ood' + 'wild' (modern generators) are test-only. Threshold 0.5 for FPR/FNR.

Videos per generator: COG 727, DynamicCrafter 682, Latte 700, OpenSora 727, Pika 704, SEINE 705, ST2V 697, SVD 739, VideoCrafter 664, ZeroScope 734, alpha 24, cogvideox 300, easyanimate 400, gen3 100, gen4.5 10, hailuo2.3 20, hunyuan 25, hunyuanvideo 100, jimeng 100, kling 100, kling-v2.1-master 25, kling2.5_turbo 15, kling2.6 20, ltxvideo 200, luma 100, marey 24, mochi-1 25, pika 125, pika2.2 25, pixverse_v5 10, ray2 24, real 8456, seedance-1-pro 24, seedance1.5_pro 20, seedance2.0 15, sora 225, sora2 10, veo2 23, veo3 24, veo3.1 10, veo31 25, vidu 150, wan2.1 24, wan2.5 10, wan2.6 10, wanx 150

| Model | Test set | n | AUC | EER | FPR (real called AI) | FNR (AI missed) |
|---|---|---|---|---|---|---|
| GenVideo only | GenVideo held-out videos (screen look) | 2849 (1424 AI) | 1.000 | 0.9% | 0.8% | 0.9% |
| GenVideo only | GenVideo held-out single frames (screen look) | 10261 (5687 AI) | 0.999 | 1.6% | 1.7% | 1.5% |
| GenVideo only | GenBuster id fakes vs held-out real (videos) | 386 (206 AI) | 0.907 | 17.5% | 48.9% | 5.3% |
| GenVideo only | GenBuster ood fakes vs held-out real (videos) | 1180 (1000 AI) | 0.906 | 16.7% | 48.9% | 5.2% |
| GenVideo only | GenBuster wild fakes vs held-out real (videos) | 330 (150 AI) | 0.747 | 30.0% | 48.9% | 23.3% |
| GenVideo only | **unseen Veo / Sora / Kling vs held-out AIGVDBench real** (videos) | 163 (122 AI) | 0.898 | 17.1% | 53.7% | 4.1% |
| GenVideo only | Rapidata other generators, held-out prompts vs AIGVDBench real | 87 (46 AI) | 0.896 | 17.4% | 53.7% | 0.0% |
| GenVideo only | dev EER (frames) | | | 5.2% | | |
| GenVideo + GenBuster-id | GenVideo held-out videos (screen look) | 2849 (1424 AI) | 0.999 | 1.0% | 1.1% | 0.9% |
| GenVideo + GenBuster-id | GenVideo held-out single frames (screen look) | 10261 (5687 AI) | 0.998 | 1.6% | 1.9% | 1.3% |
| GenVideo + GenBuster-id | GenBuster id fakes vs held-out real (videos) | 386 (206 AI) | 0.990 | 4.4% | 3.9% | 4.4% |
| GenVideo + GenBuster-id | GenBuster ood fakes vs held-out real (videos) | 1180 (1000 AI) | 0.994 | 2.3% | 3.9% | 2.0% |
| GenVideo + GenBuster-id | GenBuster wild fakes vs held-out real (videos) | 330 (150 AI) | 0.954 | 10.6% | 3.9% | 20.7% |
| GenVideo + GenBuster-id | **unseen Veo / Sora / Kling vs held-out AIGVDBench real** (videos) | 163 (122 AI) | 0.922 | 17.1% | 19.5% | 9.8% |
| GenVideo + GenBuster-id | Rapidata other generators, held-out prompts vs AIGVDBench real | 87 (46 AI) | 0.918 | 17.4% | 19.5% | 13.0% |
| GenVideo + GenBuster-id | dev EER (frames) | | | 1.9% | | |
| + round 2 (Rapidata, AIGVDBench real) | GenVideo held-out videos (screen look) | 2849 (1424 AI) | 1.000 | 1.1% | 1.4% | 0.6% |
| + round 2 (Rapidata, AIGVDBench real) | GenVideo held-out single frames (screen look) | 10261 (5687 AI) | 0.998 | 2.0% | 2.4% | 1.4% |
| + round 2 (Rapidata, AIGVDBench real) | GenBuster id fakes vs held-out real (videos) | 386 (206 AI) | 0.993 | 3.4% | 4.4% | 3.4% |
| + round 2 (Rapidata, AIGVDBench real) | GenBuster ood fakes vs held-out real (videos) | 1180 (1000 AI) | 0.995 | 2.2% | 4.4% | 1.0% |
| + round 2 (Rapidata, AIGVDBench real) | GenBuster wild fakes vs held-out real (videos) | 330 (150 AI) | 0.959 | 11.1% | 4.4% | 18.0% |
| + round 2 (Rapidata, AIGVDBench real) | **unseen Veo / Sora / Kling vs held-out AIGVDBench real** (videos) | 163 (122 AI) | 0.969 | 7.3% | 17.1% | 3.3% |
| + round 2 (Rapidata, AIGVDBench real) | Rapidata other generators, held-out prompts vs AIGVDBench real | 87 (46 AI) | 0.976 | 6.5% | 17.1% | 0.0% |
| + round 2 (Rapidata, AIGVDBench real) | dev EER (frames) | | | 1.9% | | |

## Shipped model (+ round 2 (Rapidata, AIGVDBench real)): modern generators never seen in training (screen look, share caught at 0.5)

| Subset | Generator | videos | caught |
|---|---|---|---|
| ood | gen3 | 100 | 99.0% |
| ood | jimeng | 100 | 100.0% |
| ood | kling | 100 | 96.0% |
| ood | luma | 100 | 99.0% |
| ood | pika | 100 | 100.0% |
| ood | sora | 200 | 99.0% |
| ood | vidu | 150 | 99.3% |
| ood | wanx | 150 | 99.3% |
| wild | gen4.5 | 10 | 90.0% |
| wild | hailuo2.3 | 20 | 80.0% |
| wild | kling2.5_turbo | 15 | 100.0% |
| wild | kling2.6 | 20 | 95.0% |
| wild | pixverse_v5 | 10 | 90.0% |
| wild | seedance1.5_pro | 20 | 80.0% |
| wild | seedance2.0 | 15 | 46.7% |
| wild | sora2 | 10 | 70.0% |
| wild | veo3.1 | 10 | 90.0% |
| wild | wan2.5 | 10 | 80.0% |
| wild | wan2.6 | 10 | 80.0% |
| real | held-out GenBuster real | 180 | 4.4% called AI |
| unseen (Rapidata) | kling-v2.1-master | 25 | 96.0% |
| unseen (Rapidata) | sora | 25 | 96.0% |
| unseen (Rapidata) | veo2 | 23 | 91.3% |
| unseen (Rapidata) | veo3 | 24 | 100.0% |
| unseen (Rapidata) | veo31 | 25 | 100.0% |
| real | held-out AIGVDBench real | 41 | 17.1% called AI |

## Leave one generator out (GenVideo; trained without it; its videos + held-out real)

| Unseen generator | AI videos | caught at 0.5 | AUC vs real |
|---|---|---|---|
| COG | 727 | 81.8% | 0.992 |
| DynamicCrafter | 682 | 100.0% | 1.000 |
| Latte | 700 | 67.6% | 0.972 |
| OpenSora | 727 | 95.7% | 0.997 |
| Pika | 704 | 95.0% | 0.995 |
| SEINE | 705 | 98.7% | 0.999 |
| ST2V | 697 | 98.7% | 0.999 |
| SVD | 739 | 99.6% | 1.000 |
| VideoCrafter | 664 | 99.7% | 1.000 |
| ZeroScope | 734 | 99.2% | 0.999 |

Shipped: **+ round 2 (Rapidata, AIGVDBench real)** (lowest dev EER).

## Round 2 notes (2026-12-23)

- New data (`tools/fetch_new_av.py`): 350 Rapidata AI clips (first 1 s of each, streamed with ffmpeg; 14 generators,
  25 each) and 200 AIGVDBench real videos (uniform random sample of the 20,000 in Real.zip). Veo 2/3/3.1, Sora and
  Kling 2.1 are never trained on and never used to choose ("unseen").
- Chosen by the pre-set rule (lowest dev EER): round 2 and the round-1 recipe both round to 1.9%; round 2 is lower.
- Test, scored once: unseen Veo / Sora / Kling EER 17.1% -> 7.3% (AUC 0.922 -> 0.969); other Rapidata generators on
  held-out prompts 17.4% -> 6.5%; GenBuster id 4.4% -> 3.4%, ood 2.3% -> 2.2%, wild 10.6% -> 11.1% (slightly worse).
- Weak spot: 17.1% of held-out AIGVDBench real videos (7 of 41) are called AI; that set includes CGI cartoons.
- An earlier round-2 head trained on a partial download (82 AI / 20 real) was replaced by this one.

## Round 3 (2026-12-24): varied real video, 2026 generators, player-look augmentation

Asked for by Rushi in chat on 2026-12-24 ("the video and audios are not soo accurate train it first"). Data from `tools/fetch_video_r3.py` (sources, licences: packaging/THIRD_PARTY.md; per-clip manifest in train_data/video_r3). Round-3 clips: 4 frames from frame 8 on, each as captured, screen look and **player look** (letterboxed, translucent player controls, then screen look). Splits by group (YouTube video, prompt, archive.org item); Veo / Sora / Kling of every version are test only. Chosen by the mean of per-source dev EERs, test scored once.

Round-3 clips per source / generator (train+dev+test+unseen): aigvd-Gen2 23, aigvd-Gen3 25, aigvd-I2V-EasyAnimate 43, aigvd-I2V-LTX 37, aigvd-I2V-Pyramid-Flow 39, aigvd-I2V-SEINE 25, aigvd-I2V-SVD 38, aigvd-I2V-VideoCrafter 31, aigvd-Jimeng 27, aigvd-Luma 24, aigvd-Opensora 25, aigvd-Sora 27, aigvd-T2V-AccVideo 42, aigvd-T2V-Cogvideox1.5 41, aigvd-T2V-EasyAnimate 29, aigvd-T2V-HunyuanVideo 39, aigvd-T2V-IPOC 32, aigvd-T2V-LTX 29, aigvd-T2V-Open-Sora 31, aigvd-T2V-Pyramid-Flow 35, aigvd-T2V-RepVideo 43, aigvd-T2V-VideoCrafter 25, aigvd-T2V-Wan2.1 36, aigvd-V2V-Cogvideox1.5 32, aigvd-V2V-LTX 27, aigvd-causvid_24fps 25, aigvd-kling 28, aigvd-pika 25, aigvd-vidu 28, aigvd-wan 26, alpha 27, hailuo-02-i2v 82, hunyuan 30, kling-v2.1-master 26, marey 27, marey-i2v 81, mochi-1 28, phys-alayaworld 20, phys-cosmos-2.5 24, phys-cosmos-3-nano 22, phys-dream-x-world 25, phys-dreamina-seedance-2.0 22, phys-dreamina-seedance-2.5 23, phys-flux-3-max 29, phys-flux-3-video 23, phys-gemini-omni-1.1-flash 22, phys-gemini-omni-1.2-flash 23, phys-gemini-omni-flash 22, phys-grok-imagine-video 24, phys-grok-imagine-video-1.5 24, phys-happyhorse-1.0 23, phys-kling-2.6-pro 19, phys-kling-3.0-pro 24, phys-minimax-h3 21, phys-mischief-1 23, phys-odyssey-3-demo 26, phys-pixverse-v5.6 27, phys-sana-wm 20, phys-seedance-v1.5-pro 27, phys-veo-3.1 22, phys-veo-3.1-fast 24, phys-vidu-q3-pro 27, phys-wan-2.5-preview 21, phys-wan-2.6 20, phys-wan-2.7 22, phys-wan-3.0 22, phys-yume-1.5 28, pika 23, pika2.2 21, ray2 26, real 311, real-animation3d 279, real-cartoon 451, real-gameplay 7, real-physics-iq 21, seedance-1-pro 26, seedance-1-pro-i2v 77, sora 28, veo2 24, veo3 30, wan2.1 27

Dev (videos, EER per source): **r3: all data**: genvideo 0.9%, genbuster id 4.8%, round 2 0.0%, round 3 12.7%, round 3 player look 8.9%; **r3: varied real x3**: genvideo 0.9%, genbuster id 6.7%, round 2 4.8%, round 3 11.9%, round 3 player look 10.2%; **r3: player look balanced**: genvideo 1.0%, genbuster id 4.8%, round 2 0.0%, round 3 13.9%, round 3 player look 9.9%; **r3: player look balanced, varied real x3**: genvideo 1.2%, genbuster id 5.7%, round 2 0.0%, round 3 11.9%, round 3 player look 9.9%; **shipped (round 2)**: genvideo 0.7%, genbuster id 4.8%, round 2 0.0%, round 3 29.7%, round 3 player look 33.1% (its train/dev differ: rounds 1-2 only)

Chosen: **r3: all data**. 'Likely AI' threshold in the app = 0.6 (scoring.UNCERTAIN); FPR columns give 0.6 / 0.5.

| Test (screen look, per video) | before (shipped round 2) | after (round 3) | n |
|---|---|---|---|
| real called AI: AIGVDBench, round-2 held-out (41) | 17.1% / 17.1% | 14.6% / 14.6% | 41 |
| real called AI: AIGVDBench, round-3 held-out | 9.4% / 10.9% | 10.9% / 17.2% | 64 |
| real called AI: GenBuster held-out | 2.8% / 4.4% | 7.2% / 8.9% | 180 |
| real called AI: GenVideo held-out | 1.0% / 1.4% | 0.9% / 1.2% | 1425 |
| real called AI: cartoon (archive.org, held-out items) | 18.4% / 26.3% | 2.6% / 2.6% | 76 |
| real called AI: animation3d (archive.org, held-out items) | 58.7% / 60.3% | 17.5% / 20.6% | 63 |
| real called AI: gameplay (archive.org, held-out items) | 0.0% / 0.0% | 0.0% / 0.0% | 1 |
| real called AI: screencast (archive.org, held-out items) | nan% / nan% | nan% / nan% | 0 |
| real called AI: CGI + cartoon (archive.org, held-out) | 36.7% / 41.7% | 9.4% / 10.8% | 139 |
| real called AI: CGI + cartoon, player look | 18.0% / 20.9% | 2.9% / 6.5% | 139 |
| real called AI: AIGVDBench r3, player look | 7.8% / 7.8% | 21.9% / 28.1% | 64 |
| real called AI: Physics-IQ real footage (test only) | 42.9% / 47.6% | 52.4% / 57.1% | 21 |
| GenBuster id fakes vs held-out real: EER (AUC) | 3.4% (0.993) | 5.8% (0.988) | 386 (206 AI) |
| GenBuster ood fakes vs held-out real: EER (AUC) | 2.2% (0.995) | 2.3% (0.996) | 1180 (1000 AI) |
| GenBuster wild fakes vs held-out real: EER (AUC) | 11.1% (0.959) | 11.1% (0.945) | 330 (150 AI) |
| unseen Veo/Sora/Kling (round-2 set) vs round-2 AIGVDBench real: EER (AUC) | 7.3% (0.969) | 2.5% (0.978) | 163 (122 AI) |
| Rapidata other generators, held-out prompts vs round-2 AIGVDBench real: EER (AUC) | 6.5% (0.976) | 7.3% (0.969) | 87 (46 AI) |
| ALL unseen Veo/Sora/Kling (rounds 2+3) vs all round-2/3 held-out real: EER (AUC) | 15.2% (0.886) | 8.5% (0.968) | 586 (341 AI) |
| round-3 held-out AI vs round-3 held-out real: EER (AUC) | 33.1% (0.727) | 15.2% (0.927) | 467 (263 AI) |
| physics benchmark, 30 2026 generators vs Physics-IQ real (all test only): EER (AUC) | 49.6% (0.504) | 52.4% (0.536) | 720 (699 AI) |
| GenVideo held-out: EER (AUC) | 1.1% (1.000) | 1.2% (0.999) | 2849 (1424 AI) |

Per generator, held-out / unseen / wild AI videos caught (score > 0.6 / > 0.5; lowest video score):

| Generator | split | videos | before | after |
|---|---|---|---|---|
| aigvd-Gen2 | held-out, r3-aigvd | 2 | 100% / 100% (min 1.00) | 100% / 100% (min 1.00) |
| aigvd-Gen3 | held-out, r3-aigvd | 4 | 75% / 75% (min 0.38) | 75% / 75% (min 0.36) |
| aigvd-I2V-EasyAnimate | held-out, r3-aigvd | 9 | 22% / 22% (min 0.00) | 33% / 44% (min 0.03) |
| aigvd-I2V-LTX | held-out, r3-aigvd | 8 | 38% / 50% (min 0.00) | 38% / 38% (min 0.09) |
| aigvd-I2V-Pyramid-Flow | held-out, r3-aigvd | 9 | 44% / 44% (min 0.00) | 11% / 22% (min 0.09) |
| aigvd-I2V-SEINE | held-out, r3-aigvd | 5 | 40% / 40% (min 0.00) | 40% / 40% (min 0.01) |
| aigvd-I2V-SVD | held-out, r3-aigvd | 7 | 29% / 29% (min 0.00) | 29% / 43% (min 0.10) |
| aigvd-I2V-VideoCrafter | held-out, r3-aigvd | 5 | 60% / 80% (min 0.49) | 100% / 100% (min 0.70) |
| aigvd-Jimeng | held-out, r3-aigvd | 6 | 100% / 100% (min 0.71) | 100% / 100% (min 0.97) |
| aigvd-Luma | held-out, r3-aigvd | 6 | 100% / 100% (min 1.00) | 100% / 100% (min 0.99) |
| aigvd-T2V-AccVideo | held-out, r3-aigvd | 4 | 25% / 25% (min 0.00) | 50% / 75% (min 0.11) |
| aigvd-T2V-Cogvideox1.5 | held-out, r3-aigvd | 8 | 50% / 50% (min 0.08) | 100% / 100% (min 0.86) |
| aigvd-T2V-EasyAnimate | held-out, r3-aigvd | 10 | 50% / 50% (min 0.01) | 70% / 70% (min 0.03) |
| aigvd-T2V-HunyuanVideo | held-out, r3-aigvd | 4 | 50% / 50% (min 0.01) | 100% / 100% (min 0.63) |
| aigvd-T2V-IPOC | held-out, r3-aigvd | 6 | 50% / 50% (min 0.00) | 83% / 83% (min 0.02) |
| aigvd-T2V-LTX | held-out, r3-aigvd | 6 | 17% / 33% (min 0.02) | 50% / 50% (min 0.33) |
| aigvd-T2V-Pyramid-Flow | held-out, r3-aigvd | 5 | 0% / 0% (min 0.00) | 20% / 20% (min 0.20) |
| aigvd-T2V-RepVideo | held-out, r3-aigvd | 11 | 55% / 55% (min 0.00) | 82% / 91% (min 0.20) |
| aigvd-T2V-VideoCrafter | held-out, r3-aigvd | 4 | 50% / 50% (min 0.00) | 75% / 75% (min 0.11) |
| aigvd-T2V-Wan2.1 | held-out, r3-aigvd | 10 | 20% / 20% (min 0.00) | 40% / 50% (min 0.02) |
| aigvd-V2V-Cogvideox1.5 | held-out, r3-aigvd | 9 | 33% / 33% (min 0.00) | 56% / 67% (min 0.10) |
| aigvd-V2V-LTX | held-out, r3-aigvd | 4 | 0% / 0% (min 0.00) | 50% / 50% (min 0.05) |
| aigvd-causvid_24fps | held-out, r3-aigvd | 5 | 80% / 80% (min 0.23) | 100% / 100% (min 0.65) |
| aigvd-pika | held-out, r3-aigvd | 4 | 100% / 100% (min 0.96) | 100% / 100% (min 1.00) |
| aigvd-vidu | held-out, r3-aigvd | 9 | 67% / 67% (min 0.00) | 78% / 78% (min 0.00) |
| aigvd-wan | held-out, r3-aigvd | 5 | 100% / 100% (min 0.83) | 100% / 100% (min 0.97) |
| alpha | held-out, r3-rapidata | 4 | 100% / 100% (min 0.89) | 100% / 100% (min 0.83) |
| hailuo-02-i2v | held-out, r3-rapidata | 16 | 81% / 81% (min 0.04) | 100% / 100% (min 0.63) |
| hunyuan | held-out, r3-rapidata | 7 | 100% / 100% (min 0.94) | 100% / 100% (min 0.99) |
| marey | held-out, r3-rapidata | 6 | 100% / 100% (min 0.85) | 100% / 100% (min 0.88) |
| marey-i2v | held-out, r3-rapidata | 15 | 93% / 93% (min 0.35) | 100% / 100% (min 0.93) |
| mochi-1 | held-out, r3-rapidata | 5 | 100% / 100% (min 0.77) | 80% / 100% (min 0.59) |
| phys-alayaworld | held-out, r3-rapidata | 20 | 25% / 35% (min 0.00) | 30% / 30% (min 0.04) |
| phys-cosmos-2.5 | held-out, r3-rapidata | 24 | 50% / 58% (min 0.03) | 71% / 79% (min 0.12) |
| phys-cosmos-3-nano | held-out, r3-rapidata | 22 | 14% / 14% (min 0.00) | 32% / 36% (min 0.09) |
| phys-dream-x-world | held-out, r3-rapidata | 25 | 44% / 56% (min 0.00) | 60% / 68% (min 0.05) |
| phys-dreamina-seedance-2.0 | held-out, r3-rapidata | 22 | 32% / 41% (min 0.00) | 45% / 59% (min 0.09) |
| phys-dreamina-seedance-2.5 | held-out, r3-rapidata | 23 | 35% / 39% (min 0.00) | 35% / 39% (min 0.01) |
| phys-flux-3-max | held-out, r3-rapidata | 29 | 41% / 48% (min 0.00) | 41% / 55% (min 0.12) |
| phys-flux-3-video | held-out, r3-rapidata | 23 | 43% / 48% (min 0.00) | 48% / 57% (min 0.01) |
| phys-gemini-omni-1.1-flash | held-out, r3-rapidata | 22 | 55% / 59% (min 0.00) | 55% / 64% (min 0.17) |
| phys-gemini-omni-1.2-flash | held-out, r3-rapidata | 23 | 43% / 43% (min 0.01) | 43% / 57% (min 0.06) |
| phys-gemini-omni-flash | held-out, r3-rapidata | 22 | 41% / 45% (min 0.01) | 45% / 55% (min 0.10) |
| phys-grok-imagine-video | held-out, r3-rapidata | 24 | 42% / 50% (min 0.01) | 54% / 67% (min 0.13) |
| phys-grok-imagine-video-1.5 | held-out, r3-rapidata | 24 | 42% / 42% (min 0.01) | 29% / 42% (min 0.08) |
| phys-happyhorse-1.0 | held-out, r3-rapidata | 23 | 35% / 35% (min 0.00) | 43% / 52% (min 0.08) |
| phys-minimax-h3 | held-out, r3-rapidata | 21 | 62% / 71% (min 0.02) | 81% / 90% (min 0.10) |
| phys-mischief-1 | held-out, r3-rapidata | 23 | 35% / 43% (min 0.02) | 48% / 57% (min 0.04) |
| phys-odyssey-3-demo | held-out, r3-rapidata | 26 | 31% / 38% (min 0.00) | 42% / 46% (min 0.12) |
| phys-pixverse-v5.6 | held-out, r3-rapidata | 27 | 41% / 48% (min 0.00) | 52% / 59% (min 0.17) |
| phys-sana-wm | held-out, r3-rapidata | 20 | 75% / 80% (min 0.02) | 80% / 85% (min 0.09) |
| phys-seedance-v1.5-pro | held-out, r3-rapidata | 27 | 41% / 48% (min 0.00) | 48% / 52% (min 0.02) |
| phys-vidu-q3-pro | held-out, r3-rapidata | 27 | 30% / 37% (min 0.00) | 44% / 44% (min 0.06) |
| phys-wan-2.5-preview | held-out, r3-rapidata | 21 | 43% / 52% (min 0.01) | 38% / 43% (min 0.09) |
| phys-wan-2.6 | held-out, r3-rapidata | 20 | 35% / 40% (min 0.07) | 50% / 65% (min 0.28) |
| phys-wan-2.7 | held-out, r3-rapidata | 22 | 41% / 45% (min 0.00) | 45% / 73% (min 0.10) |
| phys-wan-3.0 | held-out, r3-rapidata | 22 | 36% / 50% (min 0.01) | 36% / 50% (min 0.05) |
| phys-yume-1.5 | held-out, r3-rapidata | 28 | 43% / 50% (min 0.01) | 46% / 57% (min 0.09) |
| pika | held-out, r3-rapidata | 8 | 100% / 100% (min 0.92) | 100% / 100% (min 0.95) |
| pika2.2 | held-out, r3-rapidata | 4 | 100% / 100% (min 0.95) | 100% / 100% (min 0.93) |
| ray2 | held-out, r3-rapidata | 5 | 80% / 80% (min 0.37) | 80% / 80% (min 0.35) |
| seedance-1-pro | held-out, r3-rapidata | 6 | 100% / 100% (min 0.98) | 100% / 100% (min 0.89) |
| seedance-1-pro-i2v | held-out, r3-rapidata | 15 | 80% / 87% (min 0.09) | 80% / 87% (min 0.20) |
| wan2.1 | held-out, r3-rapidata | 7 | 100% / 100% (min 0.95) | 100% / 100% (min 0.97) |
| alpha | held-out, rapidata | 5 | 100% / 100% (min 0.96) | 100% / 100% (min 0.94) |
| hunyuan | held-out, rapidata | 4 | 100% / 100% (min 0.62) | 100% / 100% (min 0.61) |
| marey | held-out, rapidata | 6 | 100% / 100% (min 0.95) | 100% / 100% (min 0.79) |
| mochi-1 | held-out, rapidata | 7 | 100% / 100% (min 0.77) | 71% / 71% (min 0.33) |
| pika | held-out, rapidata | 5 | 100% / 100% (min 1.00) | 100% / 100% (min 0.98) |
| pika2.2 | held-out, rapidata | 8 | 100% / 100% (min 0.98) | 100% / 100% (min 0.99) |
| ray2 | held-out, rapidata | 3 | 100% / 100% (min 0.86) | 100% / 100% (min 0.71) |
| seedance-1-pro | held-out, rapidata | 3 | 100% / 100% (min 0.89) | 100% / 100% (min 0.98) |
| wan2.1 | held-out, rapidata | 5 | 100% / 100% (min 0.98) | 100% / 100% (min 0.98) |
| aigvd-Opensora | unseen, r3-aigvd | 25 | 92% / 96% (min 0.08) | 100% / 100% (min 0.68) |
| aigvd-Sora | unseen, r3-aigvd | 27 | 96% / 96% (min 0.00) | 96% / 96% (min 0.07) |
| aigvd-T2V-Open-Sora | unseen, r3-aigvd | 31 | 29% / 32% (min 0.00) | 58% / 65% (min 0.07) |
| aigvd-kling | unseen, r3-aigvd | 28 | 82% / 82% (min 0.00) | 86% / 86% (min 0.07) |
| kling-v2.1-master | unseen, r3-rapidata | 26 | 100% / 100% (min 0.89) | 100% / 100% (min 0.90) |
| phys-kling-2.6-pro | unseen, r3-rapidata | 19 | 37% / 37% (min 0.00) | 37% / 47% (min 0.08) |
| phys-kling-3.0-pro | unseen, r3-rapidata | 24 | 62% / 62% (min 0.03) | 67% / 71% (min 0.08) |
| phys-veo-3.1 | unseen, r3-rapidata | 22 | 64% / 64% (min 0.04) | 55% / 64% (min 0.14) |
| phys-veo-3.1-fast | unseen, r3-rapidata | 24 | 54% / 58% (min 0.00) | 50% / 54% (min 0.01) |
| sora | unseen, r3-rapidata | 28 | 93% / 96% (min 0.15) | 93% / 93% (min 0.18) |
| veo2 | unseen, r3-rapidata | 24 | 88% / 88% (min 0.01) | 88% / 88% (min 0.08) |
| veo3 | unseen, r3-rapidata | 30 | 97% / 97% (min 0.35) | 100% / 100% (min 0.71) |
| kling-v2.1-master | unseen, rapidata | 25 | 96% / 96% (min 0.33) | 100% / 100% (min 0.76) |
| sora | unseen, rapidata | 25 | 96% / 96% (min 0.15) | 100% / 100% (min 0.73) |
| veo2 | unseen, rapidata | 23 | 91% / 91% (min 0.37) | 100% / 100% (min 0.62) |
| veo3 | unseen, rapidata | 24 | 96% / 100% (min 0.58) | 100% / 100% (min 0.63) |
| veo31 | unseen, rapidata | 25 | 100% / 100% (min 0.95) | 100% / 100% (min 0.91) |
| gen4.5 | GenBuster wild | 10 | 90% / 90% (min 0.18) | 100% / 100% (min 0.75) |
| hailuo2.3 | GenBuster wild | 20 | 75% / 80% (min 0.02) | 75% / 75% (min 0.01) |
| pixverse_v5 | GenBuster wild | 10 | 90% / 90% (min 0.13) | 90% / 90% (min 0.34) |
| seedance1.5_pro | GenBuster wild | 20 | 80% / 80% (min 0.00) | 85% / 85% (min 0.00) |
| seedance2.0 | GenBuster wild | 15 | 47% / 47% (min 0.00) | 67% / 67% (min 0.00) |
| wan2.5 | GenBuster wild | 10 | 80% / 80% (min 0.10) | 80% / 80% (min 0.48) |
| wan2.6 | GenBuster wild | 10 | 70% / 80% (min 0.02) | 70% / 70% (min 0.02) |
| kling2.5_turbo | GenBuster wild | 15 | 87% / 100% (min 0.52) | 93% / 93% (min 0.50) |
| kling2.6 | GenBuster wild | 20 | 85% / 95% (min 0.25) | 90% / 90% (min 0.34) |
| sora2 | GenBuster wild | 10 | 70% / 70% (min 0.00) | 70% / 80% (min 0.00) |
| veo3.1 | GenBuster wild | 10 | 80% / 90% (min 0.41) | 100% / 100% (min 0.70) |

### Round 3 notes and decision

- Data used (clips that reached training/eval; downloads were stopped after ~2 h on a shared, slow line, so about
  60% of what `fetch_video_r3.py` lists): AIGVDBench (CC BY 4.0) 311 real YouTube clips + 654 AI versions of the same
  clips (open-source T2V / I2V / V2V) + 283 closed-source; archive.org (uploader-stated PD / CC0 / CC BY / CC BY-SA,
  no NC / ND; per-clip licence in the manifest) 451 pre-1960 cartoon + 279 3D-animation + 7 gameplay clips, 0
  screencasts (not reached before the cut); Rapidata (Apache-2.0) 343 more text-to-video pool clips + 240
  image-to-video (Hailuo 02, Seedance 1 Pro, Marey); Rapidata physics benchmark (CC BY 4.0) 699 clips of 30 2026
  generators + 21 Physics-IQ real clips.
- First run trained on the physics benchmark too. It then called every Physics-IQ real clip AI (dev 2/2, test 6/6):
  the benchmark's scenes are the same for every model and it has almost no real clips, so the head learned the scene.
  The physics set is now test only. Its honest result: **neither head separates 2026 generators from real footage in
  those lab scenes (EER ~50%)**. Also from that run: YouTube real with player controls went 8% -> 19% called AI, so
  two candidates with class-balanced player-look rows were added; dev chose the plain recipe anyway. Both changes were
  made after looking at the first run's test numbers (disclosed here); the final test was then scored once.
- Better: CGI + cartoon real called AI 36.7% -> 9.4% (cartoons 18.4% -> 2.6%, 3D animation 58.7% -> 17.5%);
  round-2 AIGVDBench real 17.1% -> 14.6%; unseen Veo / Sora / Kling EER 7.3% -> 2.5% (all rounds: 15.2% -> 8.5%);
  round-3 held-out AI vs real EER 33.1% -> 15.2%; GenBuster wild 11.1% -> 11.1%.
- Worse: GenBuster held-out real called AI 2.8% -> 7.2% (5 -> 13 of 180), GenBuster id EER 3.4% -> 5.8%,
  round-3 AIGVDBench real with player controls 7.8% -> 21.9%, round-3 AIGVDBench real (screen look) 9.4% -> 10.9%.
- **Decision: not shipped.** Real-called-AI drops clearly only on CGI / cartoons; it rises on GenBuster real and on
  YouTube real seen through a player, which is how the app sees video. models/frame_head.pt stays the round-2 head;
  the round-3 head is kept as models/frame_head_r3.pt.
- Next: finish the download (screencasts, gameplay barely reached), get real footage that matches the physics
  scenes (or drop that set), and draw player look for every source, not only round 3, so controls are not a class cue.
