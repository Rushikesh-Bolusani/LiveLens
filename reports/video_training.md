# Video-frame detector training report

Frozen CLIP ViT-L/14 (32bd6428) + trained head (`frame_ssl.py`). 4 frames per video, each also as a 'screen-captured' copy (downscaled to 360-720 px, JPEG q50-90). Video score = mean of its frame scores; the app scores one frame per check, so frame-level rows are the app's number. GenBuster frames come from the first ~2 s (sequential read, for speed). Splits are video-disjoint. GenBuster-Bench 'ood' + 'wild' (modern generators) are test-only. Threshold 0.5 for FPR/FNR.

Videos per generator: COG 727, DynamicCrafter 682, Latte 700, OpenSora 727, Pika 704, SEINE 705, ST2V 697, SVD 739, VideoCrafter 664, ZeroScope 734, alpha 6, cogvideox 300, easyanimate 400, gen3 100, gen4.5 10, hailuo2.3 20, hunyuan 6, hunyuanvideo 100, jimeng 100, kling 100, kling-v2.1-master 4, kling2.5_turbo 15, kling2.6 20, ltxvideo 200, luma 100, marey 9, mochi-1 7, pika 107, pika2.2 4, pixverse_v5 10, ray2 4, real 8276, seedance-1-pro 3, seedance1.5_pro 20, seedance2.0 15, sora 208, sora2 10, veo2 6, veo3 2, veo3.1 10, veo31 4, vidu 150, wan2.1 7, wan2.5 10, wan2.6 10, wanx 150

| Model | Test set | n | AUC | EER | FPR (real called AI) | FNR (AI missed) |
|---|---|---|---|---|---|---|
| GenVideo only | GenVideo held-out videos (screen look) | 2849 (1424 AI) | 1.000 | 0.9% | 0.8% | 0.9% |
| GenVideo only | GenVideo held-out single frames (screen look) | 10261 (5687 AI) | 0.999 | 1.6% | 1.7% | 1.5% |
| GenVideo only | GenBuster id fakes vs held-out real (videos) | 386 (206 AI) | 0.907 | 17.5% | 48.9% | 5.3% |
| GenVideo only | GenBuster ood fakes vs held-out real (videos) | 1180 (1000 AI) | 0.906 | 16.7% | 48.9% | 5.2% |
| GenVideo only | GenBuster wild fakes vs held-out real (videos) | 330 (150 AI) | 0.747 | 30.0% | 48.9% | 23.3% |
| GenVideo only | **unseen Veo / Sora / Kling vs held-out AIGVDBench real** (videos) | 30 (24 AI) | 0.882 | 16.7% | 33.3% | 4.2% |
| GenVideo only | Rapidata other generators, held-out prompts vs AIGVDBench real | 19 (13 AI) | 0.897 | 16.7% | 33.3% | 0.0% |
| GenVideo only | dev EER (frames) | | | 4.9% | | |
| GenVideo + GenBuster-id | GenVideo held-out videos (screen look) | 2849 (1424 AI) | 0.999 | 1.1% | 1.4% | 0.7% |
| GenVideo + GenBuster-id | GenVideo held-out single frames (screen look) | 10261 (5687 AI) | 0.998 | 1.7% | 2.2% | 1.4% |
| GenVideo + GenBuster-id | GenBuster id fakes vs held-out real (videos) | 386 (206 AI) | 0.991 | 4.4% | 4.4% | 4.4% |
| GenVideo + GenBuster-id | GenBuster ood fakes vs held-out real (videos) | 1180 (1000 AI) | 0.995 | 1.8% | 4.4% | 1.0% |
| GenVideo + GenBuster-id | GenBuster wild fakes vs held-out real (videos) | 330 (150 AI) | 0.952 | 10.7% | 4.4% | 20.0% |
| GenVideo + GenBuster-id | **unseen Veo / Sora / Kling vs held-out AIGVDBench real** (videos) | 30 (24 AI) | 0.951 | 16.7% | 16.7% | 12.5% |
| GenVideo + GenBuster-id | Rapidata other generators, held-out prompts vs AIGVDBench real | 19 (13 AI) | 0.962 | 16.7% | 16.7% | 7.7% |
| GenVideo + GenBuster-id | dev EER (frames) | | | 1.8% | | |
| + round 2 (Rapidata, AIGVDBench real) | GenVideo held-out videos (screen look) | 2849 (1424 AI) | 1.000 | 1.1% | 1.3% | 0.7% |
| + round 2 (Rapidata, AIGVDBench real) | GenVideo held-out single frames (screen look) | 10261 (5687 AI) | 0.998 | 1.7% | 2.4% | 1.1% |
| + round 2 (Rapidata, AIGVDBench real) | GenBuster id fakes vs held-out real (videos) | 386 (206 AI) | 0.993 | 3.4% | 4.4% | 3.4% |
| + round 2 (Rapidata, AIGVDBench real) | GenBuster ood fakes vs held-out real (videos) | 1180 (1000 AI) | 0.996 | 1.9% | 4.4% | 1.2% |
| + round 2 (Rapidata, AIGVDBench real) | GenBuster wild fakes vs held-out real (videos) | 330 (150 AI) | 0.957 | 11.7% | 4.4% | 19.3% |
| + round 2 (Rapidata, AIGVDBench real) | **unseen Veo / Sora / Kling vs held-out AIGVDBench real** (videos) | 30 (24 AI) | 0.979 | 12.5% | 16.7% | 8.3% |
| + round 2 (Rapidata, AIGVDBench real) | Rapidata other generators, held-out prompts vs AIGVDBench real | 19 (13 AI) | 0.962 | 16.7% | 16.7% | 7.7% |
| + round 2 (Rapidata, AIGVDBench real) | dev EER (frames) | | | 1.7% | | |

## Shipped model (+ round 2 (Rapidata, AIGVDBench real)): modern generators never seen in training (screen look, share caught at 0.5)

| Subset | Generator | videos | caught |
|---|---|---|---|
| ood | gen3 | 100 | 98.0% |
| ood | jimeng | 100 | 100.0% |
| ood | kling | 100 | 97.0% |
| ood | luma | 100 | 99.0% |
| ood | pika | 100 | 100.0% |
| ood | sora | 200 | 99.0% |
| ood | vidu | 150 | 98.7% |
| ood | wanx | 150 | 98.7% |
| wild | gen4.5 | 10 | 90.0% |
| wild | hailuo2.3 | 20 | 75.0% |
| wild | kling2.5_turbo | 15 | 86.7% |
| wild | kling2.6 | 20 | 85.0% |
| wild | pixverse_v5 | 10 | 90.0% |
| wild | seedance1.5_pro | 20 | 85.0% |
| wild | seedance2.0 | 15 | 53.3% |
| wild | sora2 | 10 | 70.0% |
| wild | veo3.1 | 10 | 100.0% |
| wild | wan2.5 | 10 | 90.0% |
| wild | wan2.6 | 10 | 70.0% |
| real | held-out GenBuster real | 180 | 4.4% called AI |
| unseen (Rapidata) | kling-v2.1-master | 4 | 100.0% |
| unseen (Rapidata) | sora | 8 | 87.5% |
| unseen (Rapidata) | veo2 | 6 | 100.0% |
| unseen (Rapidata) | veo3 | 2 | 100.0% |
| unseen (Rapidata) | veo31 | 4 | 75.0% |
| real | held-out AIGVDBench real | 6 | 16.7% called AI |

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

- Data on a ~150 KB/s line: retrained on what had arrived, 82 Rapidata AI clips (first 1 s of each, streamed with
  ffmpeg) and 20 AIGVDBench real videos (`tools/fetch_new_av.py`). Split: 48 train, 6 dev, 19 test, 24 unseen
  (Veo 2/3/3.1, Sora, Kling 2.1: never trained on, never used to choose).
- Chosen by the pre-set rule (lowest dev EER): 1.7% vs 1.8% for the round-1 recipe. That margin is within noise.
- Test, scored once: unseen Veo / Sora / Kling AUC 0.951 -> 0.979; GenBuster id EER 4.4% -> 3.4%, ood 1.8% -> 1.9%,
  wild 10.7% -> 11.7%. Only 6 held-out AIGVDBench real videos: their 16.7% (1 of 6) means little.
- Real app (Video chip, muted, clips playing on screen), held-out clips only: 5/6 real right, 12/13 AI called AI and
  1 Uncertain (Veo 2, 55%). Of the 4 clips also played in the app with the round-1 head, 2 got worse: a real studio interview 20% -> 89% AI and
  that Veo 2 clip 100% -> 55%. Retrain again when the full download (350 AI, 200 real) lands.
