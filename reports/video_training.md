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
