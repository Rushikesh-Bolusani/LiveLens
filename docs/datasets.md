# Datasets: candidates, picks and why (Gate A input)

Checked 2026-12-22 against the live Hugging Face API (Rule 6). Rushi asked Claude to take the decisions overnight, so
the **picks** below were made by Claude; the **approval** is still Rushi's alone (`python tools/approve_dataset.py`).
Nothing here has been evaluated. Subsets are fetched by `tools/fetch_datasets.py` (seed 42) into `data/raw/`
(git-ignored, not published).

## Picked (fetched for review)

| Modality | Dataset | Licence | Access | Subset | Independence unit (`group_id`) | Contamination check |
|---|---|---|---|---|---|---|
| Text | [liamdugan/raid](https://huggingface.co/datasets/liamdugan/raid) (RAID benchmark, 11 LLMs, 8 domains) | MIT | open | 200 human + 200 AI, `attack == none`; each AI text is generated **from the same title** as its paired human text | `source_id` (human text and its AI twin stay together) | Text detector trained on HC3 only; RAID does not contain HC3. OK |
| Image | [ComplexDataLab/OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) core/test | CC BY-NC 4.0 (non-commercial; coursework OK) | open | 200 real + 200 AI, at most 20 per generator (modern generators, 2024-2026) | hash of the prompt / caption | sdxl-detector trained on Wikimedia/SDXL pairs (Colby set), umm-maybe on 2022 Reddit art: no known overlap with OpenFake. **Check per-generator rows for SDXL**: the sdxl-detector has an in-domain advantage there |
| Voice | [SpeechAntiSpoofingBenchmarks/InTheWild](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/InTheWild) (Müller et al. 2022) | Apache-2.0 (this packaging); original also on HF as mueller91/In-The-Wild (CC BY-SA 4.0) | open | 200 bona fide + 200 spoof clips, 16 kHz | **speaker** (speaker-disjoint dev/test) | AASIST trained on ASVspoof 2019 LA only; In-the-Wild is a separate, real-world set. OK. Public figures from public sources, no private individuals |

Why these: open (no forms), clear licences, real metadata for leakage-safe splits, and they are *not* the training
data of our models. They are also deliberately hard (in-the-wild audio, newest image generators), so expect modest
numbers. That is the honest picture of live use.

## Known shortcut risks to check in the report (plan 6.4 #5)
- Image: OpenFake real photos are JPEGs of varied size; fakes are often PNG at fixed sizes. If format or resolution
  alone separates classes, evaluate also on a **matched** condition (all re-encoded to JPEG q90, max side 512) and
  on the **screen-captured** condition (plan 7.3c).
- Text: human and AI lengths differ by domain; the report shows the length distribution per class.
- Voice: In-the-Wild clip durations and loudness per class are in the report.

## Not picked yet (needs Rushi)
| Dataset | Why not now |
|---|---|
| FaceForensics++, Celeb-DF, FakeAVCeleb (video) | Need an access form with Rushi's name and email: Claude must not submit personal data. **Video evaluation is blocked until Rushi applies.** Fallback (plan 7.5): build 2x2 fusion cases by swapping audio tracks with ffmpeg between permissively licensed clips |
| MLAAD (mueller91/MLAAD, CC BY-NC 4.0, gated: auto) | Many TTS tools, good for per-attack voice breakdown; needs an HF login + accepting terms (Rushi's account) |
| LibriSpeech (CC BY 4.0) | Clean read speech; good extra "real" set, but it is different in channel from the fakes (shortcut risk). Use only with matched fakes |
| Own recordings (voice, images, text) | Need Rushi and consenting people; best for the live test (Phase 8) |
| Deepfake-Eval-2024 audio | No labels exposed in the HF copy; dropped |
| HC3 | Excluded: training data of the text detector |
| ASVspoof 2019 LA | Training data of AASIST: sanity check only, never a test claim |

## Used for training and testing (22-23 Dec 2026)

Rushi asked in chat to "train, test from the internet" (22 Dec). These sets were downloaded to
`D:\Downloads\LiveLens_app_v2\train_data` (outside the repo, not published). `DATASET_APPROVED.txt` was **not** created:
`evaluate.py` stays gated; the new training scripts (`tools/train_voice.py`, `tools/train_video.py`) cite this instruction.

| Modality | Dataset (pinned commit) | Licence | Used as | Independence unit |
|---|---|---|---|---|
| Voice | SpeechAntiSpoofingBenchmarks/InTheWild | Apache-2.0 | train / dev / test | speaker |
| Voice | garystafford/deepfake-audio-detection (v4: ElevenLabs, Polly, Kokoro, Hume, Luvvoice, Speechify vs 14 YouTube videos) | CC BY 4.0 | train / dev / test | source video / TTS script |
| Voice | Own loopback recordings of the above, played through this laptop (`tools/record_loopback.py`) | derived | train (train-split clips) and test (test-split clips) | as source |
| Video | sshaiton/GenVideo-50k-shard @ 09c58bfe, shards 0-11 (10 generators + real) | MIT | train / dev / test, leave-one-generator-out | video |
| Video | l8cv/GenBuster-Bench @ 68e41ab5 | MIT | `id` train/dev/test; `ood` + `wild` (Sora, Sora 2, Veo 3.1, Kling, Gen-3/4.5, Hailuo, Seedance, Wan, PixVerse, ...) **test only** | video |

Not used: 34data/gen-videos-* (no licence or card), AIGVDBench (378 GB; reals 94 GB), GenVidBench (no licence on HF).
The provenance of the real videos in GenBuster and GenVideo is not stated on their cards (likely public web video).

### Image and text (23 Dec 2026, same authority)

| Modality | Dataset (pinned commit) | Licence | Used as |
|---|---|---|---|
| Image | ComplexDataLab/OpenFake @ d55c35d7 (core/train 2600+2600, core/test 700+700) | CC BY-NC 4.0 | train / dev (prompt-disjoint); test (unseen generators) |
| Image | TheKernel01/Tiny-GenImage @ 89c4fe9e (validation) | CC BY-NC-SA 4.0 | out-of-domain test only |
| Text | liamdugan/raid @ 865cac74 (13.2k human/AI pairs, split by source_id) | MIT | train / dev / test |
| Text | browndw/human-ai-parallel-corpus (HAP-E) @ b514ff64 | MIT | out-of-domain test only |
| Text | textsightai/ai-text-detection-benchmark-2026 @ 423b1768 | CC BY-SA 4.0 | out-of-domain test only |

The two image sets are non-commercial: fine for this student project, not for a commercial release.
HC3 (the v1 text model's training set) is not used anywhere.
