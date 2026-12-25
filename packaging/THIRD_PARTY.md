LiveLens 1.0.0 - licences and attributions
=============================================

LiveLens code: Copyright (c) 2026 Bolusani Rushikesh, MIT License (full text in LICENSE).
The MIT licence covers the LiveLens code only; the models and data below keep their own licences.

LiveLens estimates whether text, images, video or voice were made by AI. Its scores are
estimates and can be wrong; do not rely on them alone.

NON-COMMERCIAL NOTICE: the image detector head (models/image_head.pt) was trained on
OpenFake, which is licensed CC BY-NC 4.0. Do not use this build commercially.


Pretrained models shipped (frozen encoders, float16 copies)
-----------------------------------------------------------
- CLIP ViT-L/14 - OpenAI - MIT
  https://huggingface.co/openai/clip-vit-large-patch14 (commit 32bd6428)
  Licence from https://github.com/openai/CLIP (the HF card has no licence field).
- wav2vec2 XLS-R 300M - Meta AI - Apache-2.0
  https://huggingface.co/facebook/wav2vec2-xls-r-300m (commit 1a640f32)
- RoBERTa-large - Facebook AI - MIT
  https://huggingface.co/FacebookAI/roberta-large (commit 722cf37b)
- AASIST / AASIST-L (code and weights) - Copyright (c) 2021-present NAVER Corp. - MIT
  https://github.com/clovaai/aasist (commit a04c9863); full text in
  _internal/third_party/aasist/LICENSE and NOTICE. Weights trained on ASVspoof 2019 LA.
  The NOTICE also lists RawNet2 / RawNet code (MIT) and a t-DCF metrics package
  (CC BY-NC-SA 4.0); the t-DCF code is not included in LiveLens.


Detector heads trained for LiveLens, and their training data
-------------------------------------------------------------
- Text head (models/text_head.pt): trained on RAID - MIT
  liamdugan/raid, https://huggingface.co/datasets/liamdugan/raid (commit 865cac74)
- Image head (models/image_head.pt): trained on OpenFake - CC BY-NC 4.0
  ComplexDataLab/OpenFake, https://huggingface.co/datasets/ComplexDataLab/OpenFake (commit d55c35d7)
- Video frame head (models/frame_head.pt): trained on
  GenVideo-50k (shards 0-11) - MIT
    https://huggingface.co/datasets/sshaiton/GenVideo-50k-shard (commit 09c58bfe)
  GenBuster-Bench ("id" split) - MIT
    https://huggingface.co/datasets/l8cv/GenBuster-Bench (commit 68e41ab5)
  Rapidata text-2-video-human-preferences (moonvalley-marey, veo3.1) - Apache-2.0
    https://huggingface.co/datasets/Rapidata/text-2-video-human-preferences-moonvalley-marey
  AIGVDBench (Real.zip sample) - CC BY 4.0
    https://huggingface.co/datasets/AIGVDBench/AIGVDBench (commit bf48acaa)
  more AIGVDBench real + AI clips (round 3) - CC BY 4.0
  Rapidata image-to-video-human-preference-seedance-1-pro - Apache-2.0
  Rapidata image-to-video-physics-human-feedback-benchmark - CC BY 4.0 (test only, not trained on)
  archive.org cartoons / 3D animation / gameplay under uploader-stated public domain, CC0, CC BY or CC BY-SA
  (per-clip sources in dataset_manifests/video_r3 and video_r4; round 4 re-used GenBuster-Bench incl. its "wild"
  and "ood" clips as test only)
- Voice head (models/voice_head.pt): trained on
  In-the-Wild (Mueller et al. 2022) - Apache-2.0 (this packaging)
    https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/InTheWild
    The original release (mueller91/In-The-Wild) is listed as CC BY-SA 4.0.
  deepfake-audio-detection by Gary Stafford - CC BY 4.0
    https://huggingface.co/datasets/garystafford/deepfake-audio-detection
  plus the author's own speaker-loopback recordings of these clips.
  Round 3 (2026-12-24) adds:
  ASVspoof 5 track 1 eval (2 of 200 shards) - ODC-By 1.0
    https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/ASVspoof5 (commit 68aa86f9)
  Asphalon deepfake audio (shard 0) - mixed: generated clips CC BY-SA 4.0; each real clip keeps its source's
    licence (LibriSpeech CC BY 4.0, Common Voice CC0, CREMA-D ODbL, People's Speech CC BY-SA 4.0)
    https://huggingface.co/datasets/Ochakov64/asphalon-deepfake-audio (commit f7fdf8c4)
  ElevenLabs v4 five-language voice acting (LAION) - CC BY 4.0
    https://huggingface.co/datasets/laion/elevenlabs-v4-five-language-voice-acting (commit 4b24030e)
  Accent Synthetic Voices (multispeak) - CC BY 4.0
    https://huggingface.co/datasets/multispeak/accent-synthetic-voices (commit fabd3edc)
  Synthetic TTS Dataset by @skypro1111 - CC BY 4.0
    https://huggingface.co/datasets/skypro1111/elevenlabs_dataset (commit 04dec809)
  (models/voice_head_r4.pt, an experiment that is not shipped, adds: LALM-emotional-damage/gpt-4o-mini-tts - MIT;
  LALM-emotional-damage/cosyvoice-clone - MIT; darknight054/med-mts-audio-kokoro-82m - Apache-2.0;
  unlimitedbytes/hailuo-ai-voices - MIT; openslr/librispeech_asr test.other - CC BY 4.0; edinburghcstr/ami SDM -
  CC BY 4.0. Test only: WpythonW/elevenlabs_multilingual_v2-technical-speech - Apache-2.0; google/fleurs en_us -
  CC BY 4.0. Revisions in tools/fetch_voice_r4.py.)

Datasets used only to test (not used to train anything shipped): HAP-E
(browndw/human-ai-parallel-corpus, MIT), textsightai/ai-text-detection-benchmark-2026
(CC BY-SA 4.0), TheKernel01/Tiny-GenImage (CC BY-NC-SA 4.0), Mia11939/seedtts-test-en-f5tts-maskgct-outputs
(F5-TTS / MaskGCT speech, CC BY 4.0).


Bundled program
---------------
- Tesseract OCR 5.4.0 (UB Mannheim Windows build) - Apache-2.0
  https://github.com/tesseract-ocr/tesseract ; build: https://github.com/UB-Mannheim/tesseract/wiki
  Full text: tesseract/LICENSE.txt. eng.traineddata from tesseract-ocr/tessdata (Apache-2.0).
  Its DLLs carry their own permissive licences [NOT VERIFIED one by one]: Leptonica (BSD-2),
  libarchive (BSD-2), OpenSSL 3 libcrypto (Apache-2.0), zlib, libpng, libjpeg-turbo (IJG/BSD),
  libtiff, libwebp (BSD-3), OpenJPEG (BSD-2), giflib (MIT), zstd (BSD-3), lz4 (BSD-2),
  xz/liblzma (0BSD/public domain), bzip2, libdeflate (MIT), LERC (Apache-2.0), libb2 (CC0),
  expat (MIT), JBIG-KIT libjbig (GPL-2.0-or-later, confirmed: https://www.cl.cam.ac.uk/~mgk25/jbigkit/),
  libiconv (LGPL-2.1+), libstdc++ / libgcc (GPL-3.0 with GCC Runtime Library Exception), winpthreads (MIT/BSD).

  GPL notice: because libtiff links JBIG-KIT, the tesseract/ folder as a whole is distributed under the
  GNU GPL version 3 (full text: tesseract/GPL-3.0.txt). LiveLens itself only starts tesseract.exe as a
  separate program, so LiveLens stays under its MIT licence. The binaries are unmodified from the
  UB Mannheim build. Corresponding source:
    Tesseract  https://github.com/tesseract-ocr/tesseract/tree/5.4.0
    JBIG-KIT   https://www.cl.cam.ac.uk/~mgk25/jbigkit/
    Other DLLs MSYS2 MINGW64 packages, sources at https://github.com/msys2/MINGW-packages
  Written offer: for three years from the release date, the LiveLens author will provide this source
  on request (open an issue at https://github.com/Rushikesh-Bolusani/LiveLens).


Python runtime and libraries inside _internal/ [NOT VERIFIED one by one]
------------------------------------------------------------------------
Python (PSF), PyTorch (BSD-3) with NVIDIA CUDA runtime libraries (NVIDIA CUDA EULA,
redistributable), Hugging Face transformers / tokenizers (Apache-2.0), pywebview (BSD-3),
NumPy (BSD-3), Pillow (MIT-CMU), librosa (ISC), soxr (LGPL-2.1+), soundcard (BSD-3),
mss (MIT), pytesseract (Apache-2.0).
