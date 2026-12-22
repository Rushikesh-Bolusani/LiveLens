# Video-frame detector training report

Frozen CLIP ViT-L/14 (32bd6428) + trained head (`frame_ssl.py`). 4 frames per video, each also as a 'screen-captured' copy (downscaled to 360-720 px, JPEG q50-90). Video score = mean of its frame scores; the app scores one frame per check, so frame-level rows are the app's number. GenBuster frames come from the first ~2 s (sequential read, for speed). Splits are video-disjoint. GenBuster-Bench 'ood' + 'wild' (modern generators) are test-only. Threshold 0.5 for FPR/FNR.

Videos per generator: COG 727, DynamicCrafter 682, Latte 700, OpenSora 727, Pika 704, SEINE 705, ST2V 697, SVD 739, VideoCrafter 664, ZeroScope 734, cogvideox 300, easyanimate 400, gen3 100, gen4.5 10, hailuo2.3 20, hunyuanvideo 100, jimeng 100, kling 100, kling2.5_turbo 15, kling2.6 20, ltxvideo 200, luma 100, pika 100, pixverse_v5 10, real 8256, seedance1.5_pro 20, seedance2.0 15, sora 200, sora2 10, veo3.1 10, vidu 150, wan2.5 10, wan2.6 10, wanx 150

| Model | Test set | n | AUC | EER | FPR (real called AI) | FNR (AI missed) |
|---|---|---|---|---|---|---|
| GenVideo only | GenVideo held-out videos (screen look) | 2849 (1424 AI) | 1.000 | 0.9% | 0.8% | 0.9% |
| GenVideo only | GenVideo held-out single frames (screen look) | 10261 (5687 AI) | 0.999 | 1.6% | 1.7% | 1.5% |
| GenVideo only | GenBuster id fakes vs held-out real (videos) | 386 (206 AI) | 0.907 | 17.5% | 48.9% | 5.3% |
| GenVideo only | GenBuster ood fakes vs held-out real (videos) | 1180 (1000 AI) | 0.906 | 16.7% | 48.9% | 5.2% |
| GenVideo only | GenBuster wild fakes vs held-out real (videos) | 330 (150 AI) | 0.747 | 30.0% | 48.9% | 23.3% |
| GenVideo only | dev EER (frames) | | | 4.9% | | |
| GenVideo + GenBuster-id | GenVideo held-out videos (screen look) | 2849 (1424 AI) | 0.999 | 1.1% | 1.4% | 0.7% |
| GenVideo + GenBuster-id | GenVideo held-out single frames (screen look) | 10261 (5687 AI) | 0.998 | 1.7% | 2.2% | 1.4% |
| GenVideo + GenBuster-id | GenBuster id fakes vs held-out real (videos) | 386 (206 AI) | 0.991 | 4.4% | 4.4% | 4.4% |
| GenVideo + GenBuster-id | GenBuster ood fakes vs held-out real (videos) | 1180 (1000 AI) | 0.995 | 1.8% | 4.4% | 1.0% |
| GenVideo + GenBuster-id | GenBuster wild fakes vs held-out real (videos) | 330 (150 AI) | 0.952 | 10.7% | 4.4% | 20.0% |
| GenVideo + GenBuster-id | dev EER (frames) | | | 1.8% | | |

## Shipped model (GenVideo + GenBuster-id): modern generators never seen in training (screen look, share caught at 0.5)

| Subset | Generator | videos | caught |
|---|---|---|---|
| ood | gen3 | 100 | 98.0% |
| ood | jimeng | 100 | 100.0% |
| ood | kling | 100 | 98.0% |
| ood | luma | 100 | 100.0% |
| ood | pika | 100 | 100.0% |
| ood | sora | 200 | 99.0% |
| ood | vidu | 150 | 99.3% |
| ood | wanx | 150 | 98.0% |
| wild | gen4.5 | 10 | 90.0% |
| wild | hailuo2.3 | 20 | 75.0% |
| wild | kling2.5_turbo | 15 | 93.3% |
| wild | kling2.6 | 20 | 85.0% |
| wild | pixverse_v5 | 10 | 90.0% |
| wild | seedance1.5_pro | 20 | 75.0% |
| wild | seedance2.0 | 15 | 60.0% |
| wild | sora2 | 10 | 70.0% |
| wild | veo3.1 | 10 | 90.0% |
| wild | wan2.5 | 10 | 90.0% |
| wild | wan2.6 | 10 | 70.0% |
| real | held-out GenBuster real | 180 | 4.4% called AI |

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

Shipped: **GenVideo + GenBuster-id** (lowest dev EER).
