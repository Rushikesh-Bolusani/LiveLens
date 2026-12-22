# Video-frame detector training report

Frozen CLIP ViT-L/14 (32bd6428) + trained head (`frame_ssl.py`). 4 frames per video, each also as a 'screen-captured' copy (downscaled to 360-720 px, JPEG q50-90). Video score = mean of frame scores. Splits are video-disjoint. Threshold 0.5 for FPR/FNR.

Videos: 14335 (7079 AI). Generators: COG 727, DynamicCrafter 682, Latte 700, OpenSora 727, Pika 704, SEINE 705, ST2V 697, SVD 739, VideoCrafter 664, ZeroScope 734, real 7256

| Test set (videos) | n | AUC | EER | FPR (real called AI) | FNR (AI missed) |
|---|---|---|---|---|---|
| held-out videos, original frames | 2849 (1424 AI) | 0.999 | 0.7% | 0.7% | 0.7% |
| held-out videos, screen-captured look | 2849 (1424 AI) | 0.999 | 0.8% | 1.0% | 0.7% |

## Leave one generator out (trained without it; its test videos + held-out real videos)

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

Final model dev EER (frames) 1.1%.
