# Text detector training report

Frozen encoder + trained head (`text_ssl.py`). Encoders compared on RAID dev (EER, clean + simulated OCR): roberta-large 6.9%, qwen2.5-0.5b 7.8% -> shipped **roberta-large**. RAID passages are human/AI twins from the same title, cropped to the same random 40-300 words; splits are group-disjoint by source_id. Trained on clean + simulated-OCR copies. v1 = current app model (Hello-SimpleAI/chatgpt-detector-roberta, HC3). Threshold 0.5 for FPR/FNR; EER is threshold-free. Test sets were scored once, after the choice.

Data (pinned): liamdugan/raid @ 865cac74 train.csv (MIT); browndw/human-ai-parallel-corpus @ b514ff64 (MIT); textsightai/ai-text-detection-benchmark-2026 @ 423b1768 (CC BY-SA 4.0). Encoders: FacebookAI/roberta-large @ 722cf37b (MIT); Qwen/Qwen2.5-0.5B @ 060db649 (Apache-2.0). HC3 is not used anywhere. Real-OCR condition: held-out passages rendered (Arial/Times/Georgia/Calibri/Segoe/Verdana, 15-22 px) and read back with Tesseract via `livelens.ocr`, i.e. the app's own OCR call.

## Main results

| Model | Test set | n | AUC [95% CI, by group] | EER | FPR (human called AI) | FNR (AI missed) |
|---|---|---|---|---|---|---|
| roberta-large | RAID held-out, clean | 5324 (2662 AI) | 0.980 [0.976-0.983] | 7.5% | 4.2% | 10.0% |
| v1 (app now) | RAID held-out, clean | 5324 (2662 AI) | 0.711 [0.698-0.722] | 34.1% | 13.3% | 50.2% |
| roberta-large | RAID held-out, simulated OCR noise | 5324 (2662 AI) | 0.978 [0.975-0.982] | 7.4% | 3.9% | 10.8% |
| v1 (app now) | RAID held-out, simulated OCR noise | 5324 (2662 AI) | 0.672 [0.658-0.684] | 36.7% | 1.6% | 86.1% |
| roberta-large | RAID held-out, **real Tesseract OCR** of rendered text | 1200 (600 AI) | 0.975 [0.966-0.982] | 7.8% | 3.5% | 12.0% |
| v1 (app now) | RAID held-out, **real Tesseract OCR** of rendered text | 1200 (600 AI) | 0.690 [0.663-0.719] | 36.0% | 6.0% | 67.3% |
| roberta-large | RAID held-out, adversarial attacks (11 kinds) | 5266 (2633 AI) | 0.960 [0.954-0.964] | 11.6% | 3.7% | 19.4% |
| v1 (app now) | RAID held-out, adversarial attacks (11 kinds) | 5266 (2633 AI) | 0.645 [0.630-0.659] | 39.0% | 10.5% | 61.6% |
| roberta-large | **OOD HAP-E** (GPT-4o, 4o-mini, Llama-3 Instruct, 2024) | 3000 (1500 AI) | 0.967 [0.961-0.973] | 8.0% | 11.9% | 7.4% |
| v1 (app now) | **OOD HAP-E** (GPT-4o, 4o-mini, Llama-3 Instruct, 2024) | 3000 (1500 AI) | 0.800 [0.786-0.816] | 28.7% | 4.4% | 63.8% |
| roberta-large | **OOD TextSight 2026** (Claude Opus 5, GPT-4.1, Qwen, ...) | 394 (56 AI) | 0.782 [0.699-0.852] | 28.4% | 6.5% | 42.9% |
| v1 (app now) | **OOD TextSight 2026** (Claude Opus 5, GPT-4.1, Qwen, ...) | 394 (56 AI) | 0.434 [0.334-0.531] | 55.6% | 14.5% | 85.7% |

## Leave-one-out (retrained without it; tested on held-out sources of it, clean)

| Model | Test set | n | AUC [95% CI, by group] | EER | FPR (human called AI) | FNR (AI missed) |
|---|---|---|---|---|---|---|
| roberta-large | unseen LLM: chatgpt | 2812 (150 AI) | 0.999 [0.999-1.000] | 1.0% | 3.8% | 0.0% |
| v1 (app now) | same set: chatgpt | 2812 (150 AI) | 0.855 [0.823-0.881] | 22.4% | 13.3% | 36.0% |
| roberta-large | unseen LLM: cohere | 2822 (160 AI) | 0.902 [0.871-0.930] | 18.7% | 2.9% | 43.8% |
| v1 (app now) | same set: cohere | 2822 (160 AI) | 0.734 [0.691-0.776] | 33.4% | 13.3% | 52.5% |
| roberta-large | unseen LLM: cohere-chat | 2813 (151 AI) | 0.966 [0.949-0.979] | 9.9% | 4.4% | 17.2% |
| v1 (app now) | same set: cohere-chat | 2813 (151 AI) | 0.830 [0.787-0.867] | 24.6% | 13.3% | 39.1% |
| roberta-large | unseen LLM: gpt2 | 2951 (289 AI) | 0.959 [0.947-0.970] | 12.1% | 3.8% | 21.1% |
| v1 (app now) | same set: gpt2 | 2951 (289 AI) | 0.699 [0.665-0.730] | 36.7% | 13.3% | 56.4% |
| roberta-large | unseen LLM: gpt3 | 2834 (172 AI) | 0.976 [0.960-0.987] | 8.7% | 3.3% | 9.9% |
| v1 (app now) | same set: gpt3 | 2834 (172 AI) | 0.823 [0.788-0.854] | 24.4% | 13.3% | 37.8% |
| roberta-large | unseen LLM: gpt4 | 2796 (134 AI) | 0.993 [0.988-0.996] | 4.1% | 3.7% | 5.2% |
| v1 (app now) | same set: gpt4 | 2796 (134 AI) | 0.741 [0.696-0.782] | 33.6% | 13.3% | 54.5% |
| roberta-large | unseen LLM: llama-chat | 2969 (307 AI) | 0.999 [0.998-1.000] | 1.3% | 4.2% | 0.3% |
| v1 (app now) | same set: llama-chat | 2969 (307 AI) | 0.861 [0.839-0.883] | 22.5% | 13.3% | 31.3% |
| roberta-large | unseen LLM: mistral | 2960 (298 AI) | 0.945 [0.931-0.959] | 13.4% | 3.0% | 26.5% |
| v1 (app now) | same set: mistral | 2960 (298 AI) | 0.554 [0.515-0.596] | 45.3% | 13.3% | 71.8% |
| roberta-large | unseen LLM: mistral-chat | 2973 (311 AI) | 0.991 [0.985-0.995] | 4.5% | 3.9% | 4.5% |
| v1 (app now) | same set: mistral-chat | 2973 (311 AI) | 0.852 [0.829-0.877] | 22.8% | 13.3% | 31.2% |
| roberta-large | unseen LLM: mpt | 3015 (353 AI) | 0.964 [0.954-0.975] | 10.8% | 4.2% | 16.1% |
| v1 (app now) | same set: mpt | 3015 (353 AI) | 0.428 [0.387-0.464] | 53.5% | 13.3% | 77.1% |
| roberta-large | unseen LLM: mpt-chat | 2999 (337 AI) | 0.996 [0.989-0.999] | 2.4% | 5.5% | 0.6% |
| v1 (app now) | same set: mpt-chat | 2999 (337 AI) | 0.693 [0.659-0.730] | 34.4% | 13.3% | 46.9% |
| roberta-large | unseen domain: abstracts | 706 (353 AI) | 0.934 [0.914-0.950] | 13.9% | 5.9% | 25.8% |
| v1 (app now) | same set: abstracts | 706 (353 AI) | 0.788 [0.749-0.824] | 27.5% | 0.0% | 66.0% |
| roberta-large | unseen domain: books | 762 (381 AI) | 0.975 [0.964-0.985] | 7.6% | 11.3% | 6.8% |
| v1 (app now) | same set: books | 762 (381 AI) | 0.744 [0.707-0.781] | 29.9% | 20.5% | 33.6% |
| roberta-large | unseen domain: news | 766 (383 AI) | 0.914 [0.891-0.933] | 16.7% | 16.2% | 16.7% |
| v1 (app now) | same set: news | 766 (383 AI) | 0.734 [0.701-0.772] | 32.4% | 10.7% | 42.0% |
| roberta-large | unseen domain: poetry | 680 (340 AI) | 0.962 [0.950-0.974] | 10.3% | 6.2% | 13.2% |
| v1 (app now) | same set: poetry | 680 (340 AI) | 0.720 [0.684-0.755] | 31.5% | 1.8% | 82.9% |
| roberta-large | unseen domain: recipes | 648 (324 AI) | 0.903 [0.882-0.924] | 17.6% | 96.0% | 0.0% |
| v1 (app now) | same set: recipes | 648 (324 AI) | 0.629 [0.582-0.667] | 39.5% | 43.2% | 35.2% |
| roberta-large | unseen domain: reddit | 676 (338 AI) | 0.969 [0.957-0.979] | 9.5% | 6.5% | 11.5% |
| v1 (app now) | same set: reddit | 676 (338 AI) | 0.820 [0.790-0.849] | 23.4% | 1.8% | 63.3% |
| roberta-large | unseen domain: reviews | 368 (184 AI) | 0.939 [0.914-0.962] | 11.4% | 33.7% | 7.1% |
| v1 (app now) | same set: reviews | 368 (184 AI) | 0.839 [0.793-0.880] | 23.4% | 3.8% | 37.0% |
| roberta-large | unseen domain: wiki | 718 (359 AI) | 0.922 [0.902-0.941] | 16.4% | 35.7% | 7.2% |
| v1 (app now) | same set: wiki | 718 (359 AI) | 0.720 [0.680-0.756] | 31.2% | 21.2% | 37.6% |

## Shipped model: share called AI at 0.5, per source

| Test set | Source | n | called AI (new) | called AI (v1) |
|---|---|---|---|---|
| RAID clean | chatgpt | 150 | 99.3% | 64.0% |
| RAID clean | cohere | 160 | 68.1% | 47.5% |
| RAID clean | cohere-chat | 151 | 83.4% | 60.9% |
| RAID clean | gpt2 | 289 | 86.2% | 43.6% |
| RAID clean | gpt3 | 172 | 89.5% | 62.2% |
| RAID clean | gpt4 | 134 | 97.0% | 45.5% |
| RAID clean | human | 2662 | 4.2% | 13.3% |
| RAID clean | llama-chat | 307 | 99.7% | 68.7% |
| RAID clean | mistral | 298 | 78.9% | 28.2% |
| RAID clean | mistral-chat | 311 | 96.1% | 68.8% |
| RAID clean | mpt | 353 | 85.8% | 22.9% |
| RAID clean | mpt-chat | 337 | 99.7% | 53.1% |
| RAID attacked | alternative_spelling | 519 | 49.9% | 28.3% |
| RAID attacked | article_deletion | 478 | 40.0% | 23.4% |
| RAID attacked | homoglyph | 445 | 5.6% | 0.0% |
| RAID attacked | insert_paragraphs | 477 | 44.4% | 28.1% |
| RAID attacked | number | 489 | 47.4% | 30.9% |
| RAID attacked | paraphrase | 488 | 46.7% | 39.8% |
| RAID attacked | perplexity_misspelling | 484 | 46.3% | 29.5% |
| RAID attacked | synonym | 469 | 43.1% | 30.9% |
| RAID attacked | upper_lower | 455 | 46.2% | 27.0% |
| RAID attacked | whitespace | 513 | 43.5% | 27.1% |
| RAID attacked | zero_width_space | 449 | 47.2% | 0.0% |
| HAP-E | Meta-Llama-3-70B-Instruct | 358 | 95.3% | 58.7% |
| HAP-E | Meta-Llama-3-8B-Instruct | 356 | 96.9% | 67.4% |
| HAP-E | gpt-4o-2024-08-06 | 397 | 88.9% | 10.6% |
| HAP-E | gpt-4o-mini-2024-07-18 | 389 | 90.0% | 13.1% |
| HAP-E | human | 1500 | 11.9% | 4.4% |
| TextSight | claude-haiku-4-5 | 12 | 91.7% | 16.7% |
| TextSight | claude-opus-5 | 12 | 8.3% | 8.3% |
| TextSight | gpt-4.1 | 12 | 100.0% | 41.7% |
| TextSight | gpt-oss-120b | 12 | 66.7% | 0.0% |
| TextSight | human-pmc-esl | 183 | 6.6% | 1.6% |
| TextSight | human-wikipedia-pre2022 | 155 | 6.5% | 29.7% |
| TextSight | qwen-3.8-27b | 8 | 0.0% | 0.0% |

Layer weights (top 5, index into every-2nd hidden state): 18 0.14, 14 0.11, 20 0.11, 12 0.09, 0 0.09
Passages train/dev/test (RAID clean): 18402/2742/5324.
