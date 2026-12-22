# Image detector training report

Frozen CLIP ViT-L/14 (32bd6428) + trained MLP head (`image_ssl.py`, UnivFD recipe). Each image in 3 views: **orig** (file as published), **matched** (JPEG q90, max side 512: removes the PNG-vs-JPEG and size shortcut), **screen** (downscaled to 480/720/1024 px + JPEG q55-90: what the app's screenshot sees). FPR / FNR at threshold 0.5. AUC 95% CI: bootstrap over prompt groups (`metrics.bootstrap_ci`).

Data: ComplexDataLab/OpenFake @ d55c35d7 (CC BY-NC 4.0) core/train -> train/dev (prompt-disjoint), core/test -> test (rows whose prompt also occurs in the train pool dropped); TheKernel01/Tiny-GenImage @ 89c4fe9e (CC BY-NC-SA 4.0) validation -> cross-dataset test only (older generators + ImageNet reals, never trained on).

Images: train 4418, dev 782, test 1400, ood 1875, dropped 0

Shortcut check (orig view, share with max side >= 1024 px, real / AI): of_train 59% / 89%, of_test 33% / 90%, genimage 2% / 14%. Formats as served: of_train JPEG/PNG, of_test JPEG/PNG, genimage JPEG/PNG.

Dev EER (screen view) per candidate: all views 14.2%, orig only 20.0%, screen only 13.4%. Shipped: **screen only**.

| Model | Test set (view) | n | AUC [95% CI] | EER | FPR (real called AI) | FNR (AI missed) |
|---|---|---|---|---|---|---|
| new head | OpenFake test (orig) | 1400 (700 AI) | 0.955 [0.945, 0.964] | 11.9% | 10.4% | 13.1% |
| new head | OpenFake test (matched) | 1400 (700 AI) | 0.956 [0.947, 0.965] | 12.4% | 13.0% | 12.0% |
| new head | OpenFake test (screen) | 1400 (700 AI) | 0.950 [0.940, 0.960] | 13.1% | 11.1% | 14.3% |
| new head | Tiny-GenImage (cross-dataset) (orig) | 1875 (875 AI) | 0.688 [0.664, 0.711] | 36.0% | 15.0% | 61.8% |
| new head | Tiny-GenImage (cross-dataset) (matched) | 1875 (875 AI) | 0.749 [0.728, 0.772] | 32.3% | 16.5% | 49.6% |
| new head | Tiny-GenImage (cross-dataset) (screen) | 1875 (875 AI) | 0.735 [0.714, 0.758] | 32.6% | 10.6% | 55.4% |
| current app (Organika/sdxl-detector) | OpenFake test (orig) | 1400 (700 AI) | 0.674 [0.647, 0.701] | 37.7% | 39.4% | 35.6% |
| current app (Organika/sdxl-detector) | OpenFake test (matched) | 1400 (700 AI) | 0.695 [0.669, 0.722] | 35.0% | 35.6% | 34.7% |
| current app (Organika/sdxl-detector) | OpenFake test (screen) | 1400 (700 AI) | 0.728 [0.701, 0.755] | 33.0% | 37.0% | 28.9% |
| current app (Organika/sdxl-detector) | Tiny-GenImage (cross-dataset) (orig) | 1875 (875 AI) | 0.717 [0.694, 0.740] | 32.5% | 11.9% | 62.4% |
| current app (Organika/sdxl-detector) | Tiny-GenImage (cross-dataset) (matched) | 1875 (875 AI) | 0.608 [0.582, 0.634] | 41.7% | 22.4% | 59.8% |
| current app (Organika/sdxl-detector) | Tiny-GenImage (cross-dataset) (screen) | 1875 (875 AI) | 0.532 [0.506, 0.558] | 47.9% | 35.6% | 57.5% |

## Per generator, OpenFake test, screen view (share of AI images caught at 0.5)

| Generator | n | new head | current app |
|---|---|---|---|
| aurora-20-1-25 | 23 | 65% | 70% |
| ernie-image | 26 | 96% | 65% |
| ernie-image-turbo | 45 | 89% | 62% |
| flux.2-klein-9b | 45 | 89% | 20% |
| frames-23-1-25 | 19 | 63% | 84% |
| gpt-image-1.5 | 45 | 91% | 73% |
| gpt-image-2 | 41 | 90% | 71% |
| halfmoon-4-4-25 | 15 | 80% | 60% |
| ideogram-2.0 | 17 | 76% | 88% |
| illustrious | 45 | 100% | 89% |
| lumina-17-2-25 | 37 | 81% | 68% |
| midjourney-7 | 45 | 80% | 96% |
| nano-banana-pro | 30 | 83% | 77% |
| recraft-v2 | 16 | 62% | 88% |
| recraft-v3 | 45 | 53% | 67% |
| seedream-v5.0 | 35 | 100% | 71% |
| sora-2 | 36 | 94% | 83% |
| veo-3 | 45 | 89% | 62% |
| wan-video-2.5 | 45 | 100% | 93% |
| z-image-turbo | 45 | 91% | 58% |
| real: docci | 231 | 29% called AI | 39% called AI |
| real: imagenet | 469 | 3% called AI | 36% called AI |

## Tiny-GenImage per generator, screen view (caught at 0.5)

| Generator | n | new head | current app |
|---|---|---|---|
| real (called AI) | 1000 | 11% | 36% |
| ADM | 125 | 45% | 19% |
| BigGAN | 125 | 16% | 3% |
| GLIDE | 125 | 42% | 31% |
| Midjourney | 125 | 46% | 86% |
| SD15 | 125 | 60% | 76% |
| VQDM | 125 | 40% | 14% |
| Wukong | 125 | 63% | 67% |

## Leave one generator out (train pool, screen only; trained without it; its images vs dev reals, screen view)

| Unseen generator | AI images | caught at 0.5 | AUC vs real |
|---|---|---|---|
| dalle-3 | 96 | 95% | 0.974 |
| flux-1.1-pro | 89 | 79% | 0.895 |
| flux-mvc5000 | 53 | 72% | 0.901 |
| flux.1-dev | 150 | 81% | 0.921 |
| flux.1-schnell | 118 | 87% | 0.928 |
| flux.2-dev | 42 | 86% | 0.938 |
| gpt-image-1 | 109 | 86% | 0.945 |
| hidream-i1-full | 72 | 75% | 0.888 |
| ideogram-3.0 | 71 | 82% | 0.916 |
| midjourney-6 | 139 | 73% | 0.868 |
| sd-1.5 | 64 | 88% | 0.957 |
| sd-1.5-dreamshaper | 93 | 98% | 0.976 |
| sd-1.5-epicdream | 60 | 83% | 0.936 |
| sd-2.1 | 150 | 79% | 0.909 |
| sd-3.5 | 150 | 77% | 0.900 |
| sdxl | 116 | 82% | 0.922 |
| sdxl-epic-realism | 150 | 77% | 0.906 |
| sdxl-juggernaut | 63 | 83% | 0.917 |
| sdxl-realvis-v5 | 71 | 75% | 0.916 |
| sdxl-touchofrealism | 93 | 84% | 0.920 |
| stable-diffusion-v1-5 | 48 | 83% | 0.917 |

## Provenance

- Encoder: openai/clip-vit-large-patch14 @ 32bd64288804d66eefd0ccbe215aa642df71cc41 (MIT, github.com/openai/CLIP), frozen.
- Train/dev/test: ComplexDataLab/OpenFake @ d55c35d7425ae688a161c5026000352e0e91d331 (CC BY-NC 4.0): core/train (train pool, sampled via the HF datasets-server rows API, seed 42, AI capped at 150 per generator) and core/test (seed 43, cap 45).
- Cross-dataset: TheKernel01/Tiny-GenImage @ 89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69 (CC BY-NC-SA 4.0), validation split, 1000 real + 125 per generator.
- Current app model: Organika/sdxl-detector @ b37fede8 via `scoring.score_image` (unchanged).
- Model and view set chosen on dev only; the test sets were scored once with the shipped head.
