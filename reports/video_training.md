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

## Round 4 (2026-12-25): player look on every source, both classes; the app's own decision path

Asked for by Rushi in chat on 2026-12-25 ("The model needs video and audio training instead, because it is giving wrong readings"). Round-4 clips (re-fetched round 1-2 sources, `tools/fetch_video_r4.py`) per source / class: aigvd real 199, id real 1000, id AI 1000, ood AI 38, rapidata AI 341, wild AI 150

Dev: **r4: player look balanced per source**: mean EER 5.8% + mean app-path real called AI 6.9%; **r4: balanced, varied real x3**: mean EER 6.6% + mean app-path real called AI 9.9%; **r4: balanced, player-look rows x2**: mean EER 5.6% + mean app-path real called AI 2.6%; **shipped (rounds 1-2)**: mean EER 11.7% + mean app-path real called AI 5.3% (trained on other splits' data mix); **r3 (not shipped)**: mean EER 7.2% + mean app-path real called AI 15.5% (trained on other splits' data mix)

Chosen on dev: **r4: balanced, player-look rows x2**. Likely AI above 0.6 (scoring.UNCERTAIN); FPR columns give 0.6 / 0.5. APP PATH = frames scored as frame_ssl.score_frame does on a player-look grab, stopped by livelens.settle (EARLY video 0.35 / 0.7 after 3 frames; at most the clip's 4 frames).

| Test (per video) | shipped (rounds 1-2) | r3 (not shipped) | r4 | n |
|---|---|---|---|---|
| real called AI: AIGVDBench, round-2 held-out (41) | 14.6% / 19.5% | 14.6% / 19.5% | 9.8% / 17.1% | 41 |
| real called AI: AIGVDBench, round-3 held-out | 9.4% / 10.9% | 10.9% / 17.2% | 10.9% / 14.1% | 64 |
| real called AI: GenBuster held-out | 5.0% / 5.6% | 5.6% / 6.7% | 4.4% / 5.6% | 180 |
| real called AI: GenVideo held-out | 1.0% / 1.4% | 0.9% / 1.2% | 0.6% / 0.8% | 1425 |
| real called AI: cartoon (archive.org, held-out items) | 18.4% / 26.3% | 2.6% / 2.6% | 1.3% / 1.3% | 76 |
| real called AI: animation3d (archive.org, held-out items) | 58.7% / 60.3% | 17.5% / 20.6% | 15.9% / 19.0% | 63 |
| real called AI: gameplay (archive.org, held-out items) | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 1 |
| real called AI: screencast (archive.org, held-out items) | nan% / nan% | nan% / nan% | nan% / nan% | 0 |
| real called AI: CGI + cartoon (archive.org, held-out) | 36.7% / 41.7% | 9.4% / 10.8% | 7.9% / 9.4% | 139 |
| real called AI: CGI + cartoon, player look | 18.0% / 20.9% | 2.9% / 6.5% | 2.9% / 4.3% | 139 |
| real called AI: AIGVDBench r3, player look | 7.8% / 7.8% | 21.9% / 28.1% | 4.7% / 6.2% | 64 |
| real called AI: Physics-IQ real footage (test only) | 42.9% / 47.6% | 52.4% / 57.1% | 42.9% / 47.6% | 21 |
| GenBuster id fakes vs held-out real | 4.4% (0.993) | 4.9% (0.988) | 4.9% (0.990) | 386 (206 AI) |
| GenBuster ood fakes vs held-out real | 2.3% (0.995) | 3.2% (0.995) | 2.8% (0.995) | 1180 (1000 AI) |
| GenBuster wild fakes vs held-out real | 11.1% (0.958) | 10.6% (0.946) | 14.7% (0.938) | 330 (150 AI) |
| unseen Veo/Sora/Kling (round-2 set) vs round-2 AIGVDBench real | 6.6% (0.973) | 4.9% (0.976) | 2.4% (0.977) | 163 (122 AI) |
| Rapidata other generators, held-out prompts vs round-2 AIGVDBench real | 2.4% (0.979) | 7.3% (0.966) | 6.5% (0.972) | 87 (46 AI) |
| ALL unseen Veo/Sora/Kling (rounds 2+3) vs all round-2/3 held-out real | 15.5% (0.888) | 8.2% (0.967) | 9.4% (0.968) | 586 (341 AI) |
| round-3 held-out AI vs round-3 held-out real | 33.1% (0.727) | 15.2% (0.927) | 14.2% (0.926) | 467 (263 AI) |
| physics benchmark, 30 2026 generators vs Physics-IQ real (all test only) | 49.6% (0.504) | 52.4% (0.536) | 47.6% (0.489) | 720 (699 AI) |
| GenVideo held-out | 1.1% (1.000) | 1.2% (0.999) | 1.3% (0.999) | 2849 (1424 AI) |
| real called AI, player look: AIGVDBench (YouTube) round 2 | 2.4% / 2.4% | 12.2% / 17.1% | 2.4% / 2.4% | 41 |
| real called AI, APP PATH: AIGVDBench (YouTube) round 2 | 2.4% / 2.4% | 12.2% / 19.5% | 2.4% / 4.9% | 41 |
| real called AI, player look: AIGVDBench (YouTube) round 3 | 7.8% / 7.8% | 21.9% / 28.1% | 4.7% / 6.2% | 64 |
| real called AI, APP PATH: AIGVDBench (YouTube) round 3 | 7.8% / 7.8% | 21.9% / 28.1% | 4.7% / 6.2% | 64 |
| real called AI, player look: GenBuster | 2.2% / 3.9% | 20.0% / 28.9% | 3.3% / 4.4% | 180 |
| real called AI, APP PATH: GenBuster | 2.8% / 3.3% | 18.3% / 28.9% | 3.3% / 4.4% | 180 |
| real called AI, player look: CGI + cartoon (archive.org) | 18.0% / 20.9% | 2.9% / 6.5% | 2.9% / 4.3% | 139 |
| real called AI, APP PATH: CGI + cartoon (archive.org) | 18.7% / 20.9% | 2.9% / 6.5% | 2.9% / 4.3% | 139 |
| real called AI, player look: mean of the sources above | 7.6% | 14.2% | 3.3% |  |
| real called AI, APP PATH: mean of the sources above | 7.9% | 13.8% | 3.3% |  |
| real called AI, APP PATH: all held-out real pooled | 8.7% / 9.7% | 13.2% / 20.5% | 3.3% / 4.7% | 424 |
| APP PATH GenBuster wild vs all held-out real | 29.3% (0.803) | 20.7% (0.892) | 11.3% (0.952) | 575 (150 AI) |
| AI caught, APP PATH: GenBuster wild | 54.0% / 54.7% | 77.3% / 79.3% | 78.0% / 82.7% | 150 |
| APP PATH GenBuster ood vs all held-out real | 10.6% (0.931) | 5.3% (0.989) | 2.6% (0.997) | 463 (38 AI) |
| AI caught, APP PATH: GenBuster ood | 73.7% / 84.2% | 100.0% / 100.0% | 97.4% / 100.0% | 38 |
| APP PATH unseen Veo/Sora/Kling (all rounds) vs all held-out real | 18.5% (0.883) | 8.5% (0.970) | 8.0% (0.977) | 766 (341 AI) |
| AI caught, APP PATH: unseen Veo/Sora/Kling (all rounds) | 66.3% / 73.3% | 94.4% / 95.9% | 88.9% / 90.6% | 341 |
| APP PATH held-out AI, rounds 2-3 vs all held-out real | 26.9% (0.784) | 16.5% (0.922) | 15.3% (0.930) | 734 (309 AI) |
| AI caught, APP PATH: held-out AI, rounds 2-3 | 46.9% / 54.7% | 81.6% / 84.5% | 68.9% / 72.5% | 309 |
| APP PATH GenBuster id held-out AI vs all held-out real | 13.6% (0.931) | 10.7% (0.963) | 5.4% (0.990) | 631 (206 AI) |
| AI caught, APP PATH: GenBuster id held-out AI | 78.2% / 83.0% | 91.3% / 95.6% | 92.7% / 94.2% | 206 |

Per generator, held-out / unseen / wild AI videos caught (screen look, score > 0.6):

| Generator | split | videos | shipped (rounds 1-2) | r3 (not shipped) | r4 |
|---|---|---|---|---|---|
| aigvd-Gen2 | held-out, r3-aigvd | 2 | 100% | 100% | 100% |
| aigvd-Gen3 | held-out, r3-aigvd | 4 | 75% | 75% | 75% |
| aigvd-I2V-EasyAnimate | held-out, r3-aigvd | 9 | 22% | 33% | 33% |
| aigvd-I2V-LTX | held-out, r3-aigvd | 8 | 38% | 38% | 38% |
| aigvd-I2V-Pyramid-Flow | held-out, r3-aigvd | 9 | 44% | 11% | 33% |
| aigvd-I2V-SEINE | held-out, r3-aigvd | 5 | 40% | 40% | 40% |
| aigvd-I2V-SVD | held-out, r3-aigvd | 7 | 29% | 29% | 57% |
| aigvd-I2V-VideoCrafter | held-out, r3-aigvd | 5 | 60% | 100% | 80% |
| aigvd-Jimeng | held-out, r3-aigvd | 6 | 100% | 100% | 100% |
| aigvd-Luma | held-out, r3-aigvd | 6 | 100% | 100% | 100% |
| aigvd-T2V-AccVideo | held-out, r3-aigvd | 4 | 25% | 50% | 75% |
| aigvd-T2V-Cogvideox1.5 | held-out, r3-aigvd | 8 | 50% | 100% | 100% |
| aigvd-T2V-EasyAnimate | held-out, r3-aigvd | 10 | 50% | 70% | 70% |
| aigvd-T2V-HunyuanVideo | held-out, r3-aigvd | 4 | 50% | 100% | 50% |
| aigvd-T2V-IPOC | held-out, r3-aigvd | 6 | 50% | 83% | 83% |
| aigvd-T2V-LTX | held-out, r3-aigvd | 6 | 17% | 50% | 67% |
| aigvd-T2V-Pyramid-Flow | held-out, r3-aigvd | 5 | 0% | 20% | 40% |
| aigvd-T2V-RepVideo | held-out, r3-aigvd | 11 | 55% | 82% | 82% |
| aigvd-T2V-VideoCrafter | held-out, r3-aigvd | 4 | 50% | 75% | 75% |
| aigvd-T2V-Wan2.1 | held-out, r3-aigvd | 10 | 20% | 40% | 40% |
| aigvd-V2V-Cogvideox1.5 | held-out, r3-aigvd | 9 | 33% | 56% | 56% |
| aigvd-V2V-LTX | held-out, r3-aigvd | 4 | 0% | 50% | 50% |
| aigvd-causvid_24fps | held-out, r3-aigvd | 5 | 80% | 100% | 80% |
| aigvd-pika | held-out, r3-aigvd | 4 | 100% | 100% | 100% |
| aigvd-vidu | held-out, r3-aigvd | 9 | 67% | 78% | 67% |
| aigvd-wan | held-out, r3-aigvd | 5 | 100% | 100% | 100% |
| alpha | held-out, r3-rapidata | 4 | 100% | 100% | 100% |
| hailuo-02-i2v | held-out, r3-rapidata | 16 | 81% | 100% | 94% |
| hunyuan | held-out, r3-rapidata | 7 | 100% | 100% | 100% |
| marey | held-out, r3-rapidata | 6 | 100% | 100% | 100% |
| marey-i2v | held-out, r3-rapidata | 15 | 93% | 100% | 100% |
| mochi-1 | held-out, r3-rapidata | 5 | 100% | 80% | 100% |
| phys-alayaworld | held-out, r3-rapidata | 20 | 25% | 30% | 25% |
| phys-cosmos-2.5 | held-out, r3-rapidata | 24 | 50% | 71% | 62% |
| phys-cosmos-3-nano | held-out, r3-rapidata | 22 | 14% | 32% | 14% |
| phys-dream-x-world | held-out, r3-rapidata | 25 | 44% | 60% | 56% |
| phys-dreamina-seedance-2.0 | held-out, r3-rapidata | 22 | 32% | 45% | 45% |
| phys-dreamina-seedance-2.5 | held-out, r3-rapidata | 23 | 35% | 35% | 30% |
| phys-flux-3-max | held-out, r3-rapidata | 29 | 41% | 41% | 48% |
| phys-flux-3-video | held-out, r3-rapidata | 23 | 43% | 48% | 39% |
| phys-gemini-omni-1.1-flash | held-out, r3-rapidata | 22 | 55% | 55% | 50% |
| phys-gemini-omni-1.2-flash | held-out, r3-rapidata | 23 | 43% | 43% | 43% |
| phys-gemini-omni-flash | held-out, r3-rapidata | 22 | 41% | 45% | 27% |
| phys-grok-imagine-video | held-out, r3-rapidata | 24 | 42% | 54% | 46% |
| phys-grok-imagine-video-1.5 | held-out, r3-rapidata | 24 | 42% | 29% | 33% |
| phys-happyhorse-1.0 | held-out, r3-rapidata | 23 | 35% | 43% | 52% |
| phys-minimax-h3 | held-out, r3-rapidata | 21 | 62% | 81% | 76% |
| phys-mischief-1 | held-out, r3-rapidata | 23 | 35% | 48% | 39% |
| phys-odyssey-3-demo | held-out, r3-rapidata | 26 | 31% | 42% | 38% |
| phys-pixverse-v5.6 | held-out, r3-rapidata | 27 | 41% | 52% | 52% |
| phys-sana-wm | held-out, r3-rapidata | 20 | 75% | 80% | 60% |
| phys-seedance-v1.5-pro | held-out, r3-rapidata | 27 | 41% | 48% | 56% |
| phys-vidu-q3-pro | held-out, r3-rapidata | 27 | 30% | 44% | 30% |
| phys-wan-2.5-preview | held-out, r3-rapidata | 21 | 43% | 38% | 43% |
| phys-wan-2.6 | held-out, r3-rapidata | 20 | 35% | 50% | 50% |
| phys-wan-2.7 | held-out, r3-rapidata | 22 | 41% | 45% | 50% |
| phys-wan-3.0 | held-out, r3-rapidata | 22 | 36% | 36% | 32% |
| phys-yume-1.5 | held-out, r3-rapidata | 28 | 43% | 46% | 54% |
| pika | held-out, r3-rapidata | 8 | 100% | 100% | 100% |
| pika2.2 | held-out, r3-rapidata | 4 | 100% | 100% | 100% |
| ray2 | held-out, r3-rapidata | 5 | 80% | 80% | 80% |
| seedance-1-pro | held-out, r3-rapidata | 6 | 100% | 100% | 100% |
| seedance-1-pro-i2v | held-out, r3-rapidata | 15 | 80% | 80% | 93% |
| wan2.1 | held-out, r3-rapidata | 7 | 100% | 100% | 100% |
| alpha | held-out, rapidata | 5 | 100% | 100% | 100% |
| hunyuan | held-out, rapidata | 4 | 100% | 100% | 100% |
| marey | held-out, rapidata | 6 | 100% | 100% | 100% |
| mochi-1 | held-out, rapidata | 7 | 100% | 71% | 86% |
| pika | held-out, rapidata | 5 | 100% | 100% | 100% |
| pika2.2 | held-out, rapidata | 8 | 100% | 100% | 100% |
| ray2 | held-out, rapidata | 3 | 100% | 100% | 100% |
| seedance-1-pro | held-out, rapidata | 3 | 100% | 100% | 100% |
| wan2.1 | held-out, rapidata | 5 | 100% | 100% | 100% |
| aigvd-Opensora | unseen, r3-aigvd | 25 | 92% | 100% | 96% |
| aigvd-Sora | unseen, r3-aigvd | 27 | 96% | 96% | 96% |
| aigvd-T2V-Open-Sora | unseen, r3-aigvd | 31 | 29% | 58% | 35% |
| aigvd-kling | unseen, r3-aigvd | 28 | 82% | 86% | 86% |
| kling-v2.1-master | unseen, r3-rapidata | 26 | 100% | 100% | 100% |
| phys-kling-2.6-pro | unseen, r3-rapidata | 19 | 37% | 37% | 32% |
| phys-kling-3.0-pro | unseen, r3-rapidata | 24 | 62% | 67% | 58% |
| phys-veo-3.1 | unseen, r3-rapidata | 22 | 64% | 55% | 59% |
| phys-veo-3.1-fast | unseen, r3-rapidata | 24 | 54% | 50% | 54% |
| sora | unseen, r3-rapidata | 28 | 93% | 93% | 93% |
| veo2 | unseen, r3-rapidata | 24 | 88% | 88% | 83% |
| veo3 | unseen, r3-rapidata | 30 | 97% | 100% | 97% |
| kling-v2.1-master | unseen, rapidata | 25 | 96% | 100% | 100% |
| sora | unseen, rapidata | 25 | 100% | 100% | 100% |
| veo2 | unseen, rapidata | 23 | 91% | 100% | 96% |
| veo3 | unseen, rapidata | 24 | 100% | 100% | 100% |
| veo31 | unseen, rapidata | 25 | 100% | 100% | 100% |
| gen4.5 | GenBuster wild | 10 | 90% | 90% | 90% |
| hailuo2.3 | GenBuster wild | 20 | 80% | 75% | 80% |
| pixverse_v5 | GenBuster wild | 10 | 90% | 90% | 90% |
| seedance1.5_pro | GenBuster wild | 20 | 75% | 85% | 80% |
| seedance2.0 | GenBuster wild | 15 | 47% | 53% | 60% |
| wan2.5 | GenBuster wild | 10 | 80% | 90% | 80% |
| wan2.6 | GenBuster wild | 10 | 80% | 70% | 70% |
| kling2.5_turbo | GenBuster wild | 15 | 93% | 100% | 100% |
| kling2.6 | GenBuster wild | 20 | 85% | 90% | 85% |
| sora2 | GenBuster wild | 10 | 70% | 70% | 70% |
| veo3.1 | GenBuster wild | 10 | 80% | 90% | 90% |

### Round 4 notes and decision

- Data (`tools/fetch_video_r4.py`; per-clip manifests in dataset_manifests/video_r4): the round 1-2 raw clips had been
  deleted, so a subset was fetched again on a slow shared line and given the same four views as every round-4 clip
  (as captured, screen look, player look, and the player frame re-compressed as `frame_ssl.score_frame` does):
  GenBuster-Bench (MIT) all 1000 id real + 1000 id fake + 150 wild + 38 ood fakes (the ood download was stopped);
  AIGVDBench (CC BY 4.0) 199 of the 200 round-2 real YouTube clips; Rapidata text-2-video (Apache-2.0) 341 of the
  342 round-2 pool clips. GenVideo was not fetched again (1 GB a shard at this speed); it has no player-look rows, so it
  adds no player-look cue either way. Round-3 features (with player look) and round 1-2 features were reused as is.
- Recipe: in training, player-look rows are evened out real vs AI within each source that has both, then across all
  sources (`balance_views`), so the controls are no sign of AI. Three candidates; chosen on dev by mean per-source EER
  (screen + app path) + mean app-path real-called-AI. The test was scored once for the final run.
- Disclosure: before the round-4 clips arrived, one dry run of the same code on the old features only was scored on
  test too (YouTube real with player look 10.9%, the same candidate won on dev). Nothing was changed after it.
- GenBuster rows for every head differ from round 3's table (e.g. GenBuster real, shipped 2.8% -> 5.0%) because the
  GenBuster clips were re-fetched and their frames re-drawn (from frame 8, 12 apart); the three heads share them.
- App path: scoring clips like `livelens.decide_early` (frame = mean of the two views, `settle` 0.35 / 0.7 after 3
  frames) gives the same calls as the per-video mean within one clip on every set: the mean-based early stop does not
  let one confident frame flip a real video. **No fusion or threshold change.** Limits: our clips give 4 frames in the
  first ~1.5 s, the app takes one a second for 3-8 s; audio fusion (voice weight 0.4) was not tested here.
- Better than shipped: real called AI on the app path, all held-out real pooled 8.7% -> 3.3% (YouTube r3 7.8% -> 4.7%,
  CGI + cartoon 18.7% -> 2.9%, round-2 YouTube 2.4% -> 2.4%); screen look CGI + cartoon 36.7% -> 7.9%, GenVideo
  1.0% -> 0.6%, GenBuster 5.0% -> 4.4%; app-path EER GenBuster wild 29.3% -> 11.3%, unseen Veo / Sora / Kling
  18.5% -> 8.0%, GenBuster id 13.6% -> 5.4%. Against r3 it keeps the CGI / cartoon and unseen-generator gains and
  removes r3's player-look false positives (pooled 13.2% -> 3.3%).
- Worse than shipped: GenBuster real with player look 2.2% -> 3.3% (4 -> 6 of 180; app path 5 -> 6), GenBuster wild
  EER on the plain screen look 11.1% -> 14.7% (on the app path it improves, above), Rapidata held-out-prompt EER on the
  screen look 2.4% -> 6.5% (87 videos). Against r3 it catches fewer held-out round 2-3 AI on the app path
  (81.6% -> 68.9%; shipped 46.9%) and slightly fewer unseen (94.4% -> 88.9%; shipped 66.3%): the price of fewer false
  alarms.
- **Decision: shipped.** models/frame_head.pt is now the round-4 head (the round-2 head stays in git history;
  frame_head_r3.pt stays as the round-3 experiment). Physics-benchmark scenes are still unsolved (EER ~48%).
