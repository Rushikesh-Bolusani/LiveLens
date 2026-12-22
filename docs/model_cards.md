# Model cards (checked 2026-12-22, Rule 6)

Each row was checked against the live Hugging Face / GitHub API and the model card was read. Commits are pinned in
`scoring.py` / `third_party/`.

| Mode | Model | Source, commit | Licence | Trained on | Input | Labels -> P(AI) |
|---|---|---|---|---|---|---|
| Voice (default, v2) | wav2vec2 XLS-R 300M (frozen) + trained head `models/voice_head.pt` | HF facebook/wav2vec2-xls-r-300m @ 1a640f32ac3e39899438a2931f9924c02f080a54 | Apache-2.0 (encoder); head trained here | encoder: 436k h of public speech (self-supervised); head: In-the-Wild + garystafford + loopback recordings | 16 kHz, loudness-normalised, 4 s windows | sigmoid(head) |
| Video frames (v2) | CLIP ViT-L/14 (frozen) + trained head `models/frame_head.pt` (UnivFD recipe) | HF openai/clip-vit-large-patch14 @ 32bd64288804d66eefd0ccbe215aa642df71cc41 | MIT (github.com/openai/CLIP; HF card has no licence field) | encoder: 400M web image-text pairs; head: GenVideo + GenBuster-id | RGB frame, CLIP preprocessing | sigmoid(head) |
| Voice (fallback, v1) | AASIST-L | github.com/clovaai/aasist @ a04c9863f63d44471dde8a6abcb3b082b07cd1d1 (weights copied into `third_party/aasist`) | MIT | ASVspoof 2019 LA train | 16 kHz mono, 64,600 samples (~4.04 s) | softmax index 0 = spoof |
| Voice | AASIST | same repo | MIT | ASVspoof 2019 LA train | same | same |
| Voice (upgrade, L6) | W2V2-AASIST | HF SpeechAntiSpoofingBenchmarks/W2V2-AASIST @ c35ebb46ef941067989ae751d956479e640f6459 | MIT | Not stated on card (badges report EER 0.22% ASVspoof2019 LA, 11.22% In-the-Wild) | 16 kHz, 64,600 samples | not integrated; 1.27 GB |
| Text | chatgpt-detector-roberta | HF Hello-SimpleAI/chatgpt-detector-roberta @ d2b342c61775d5dd0221808a79983ed3b86ffd86 | **None stated** on card (base roberta-base is MIT; HC3 data is CC BY-SA). Coursework use only. | **All of HC3**, 1 epoch, ChatGPT (Dec 2022) answers vs human answers | English text, 512 tokens max | label `ChatGPT` |
| Image (app default) | sdxl-detector (Swin) | HF Organika/sdxl-detector @ b37fede8562cb72b89ec201c0987f96ba21b518a | CC BY-NC 3.0 (non-commercial) | umm-maybe detector fine-tuned on Wikimedia vs SDXL image pairs (Colby/autotrain-data-sdxl-detection) | RGB image | label `artificial` |
| Image (alt, comparison) | AI-image-detector (Swin) | HF umm-maybe/AI-image-detector @ c7e223baf11bc40528af364ba7bdea030ef42f9e | Card metadata says CC BY 4.0, card text says CC BY-ND 4.0: treat as BY-ND | Artistic images scraped from Reddit (Oct 2022): VQGAN+CLIP era, **no** SDXL / Midjourney 5 / DALL-E 3 | RGB image | label `artificial` |
| Video (face, L5) | DeepfakeBench | github.com/SCLBD/DeepfakeBench @ f188b1c105465e2e5377eb536a95022ae0e4522d | CC BY-NC 4.0 | FaceForensics++ (per repo) | face crops | not integrated |
| Image (GitHub option) | ClipBased-SyntheticImageDetection | github.com/grip-unina/ClipBased-SyntheticImageDetection @ c76ef7f5e158c5aba9e55b8b94ab0079720d281e | Apache-2.0 | see repo | image | not integrated (needs git-lfs weights) |

## Contamination rules (never test a model on its training data)
- Text: **exclude HC3** (any split) from text evaluation.
- Voice: **exclude ASVspoof 2019 LA train** from any test claim; ASVspoof 2019 eval only as a sanity check.
- Image (sdxl-detector): **exclude Wikimedia/SDXL pairs from Colby/autotrain-data-sdxl-detection**; be careful with
  other Wikimedia-vs-SDXL sets (same recipe, possible overlap). Image (umm-maybe): exclude its Reddit art set (not public).
- Video (DeepfakeBench, if added): exclude FaceForensics++ train split.

## Warnings from the cards themselves
- umm-maybe: "general computer imagery (webcams, screenshots, etc.) may throw it off". LiveLens scores screenshots,
  so the screen-captured condition (plan 7.3c) is essential.
- sdxl-detector: may be weaker on non-SDXL generators and older models than umm-maybe. Hence the dev comparison.
- The text detector only saw early ChatGPT answers: expect drops on newer chatbots and on paraphrased text.
