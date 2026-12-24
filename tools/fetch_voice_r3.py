"""Download the round-3 voice data: recent TTS / voice-clone systems plus real speech, pinned revisions, all to D:.
Authorised by Rushi in chat on 2026-12-24 ("the video and audios are not soo accurate train it first"); this does not
touch DATASET_APPROVED.txt. Licences were read on each dataset page on 2026-12-24 (also in packaging/THIRD_PARTY.md).

  asv5    SpeechAntiSpoofingBenchmarks/ASVspoof5 (ODC-By 1.0): ASVspoof 5 track 1 eval, real (MLS) + 16 TTS/VC attacks.
          2 of 200 shards (0 and 50).
  el4     laion/elevenlabs-v4-five-language-voice-acting (CC BY 4.0): ElevenLabs v4, 24 voices, 5 languages. 10 of 17 tars.
  elacc   multispeak/accent-synthetic-voices (CC BY 4.0): ElevenLabs, 30 voices, 5 English accents. 6 clips a voice.
  eluk    skypro1111/elevenlabs_dataset (CC BY 4.0): ElevenLabs, Ukrainian.
  f5mg    Mia11939/seedtts-test-en-f5tts-maskgct-outputs (CC BY 4.0): F5-TTS v1 + MaskGCT. TEST only (unseen systems).
Not fetched (the connection was too slow on 2026-12-24): LALM-emotional-damage/cosyvoice-clone (MIT, CosyVoice),
unlimitedbytes/hailuo-ai-voices (MIT, Hailuo), rokeya71/KokoroTTS-af-Synthetic-QA (MIT, Kokoro; one 2.2 GB row group).
Real speech also comes from train_data/asphalon-deepfake-audio (round 2: LibriSpeech CC BY 4.0, Common Voice CC0,
CREMA-D ODbL, People's Speech CC BY-SA 4.0; its fakes are Sesame CSM clones).

  python -I tools/fetch_voice_r3.py
"""
import csv
import os
import sys

from huggingface_hub import hf_hub_download

OUT = r"D:\Downloads\LiveLens_app_v2\train_data\voice_r3"
REPOS = {
    "asv5": ("SpeechAntiSpoofingBenchmarks/ASVspoof5", "68aa86f91a96e52d34bc1d2e1894d0fa8022dd39"),
    "el4": ("laion/elevenlabs-v4-five-language-voice-acting", "4b24030e508c0e42b49647bddb96598a7aed884b"),
    "elacc": ("multispeak/accent-synthetic-voices", "fabd3edcec56fa2c0aee3826d13a902cdbd09fa6"),
    "eluk": ("skypro1111/elevenlabs_dataset", "04dec809aafb414200d7f65c5021c53d73915d24"),
    "f5mg": ("Mia11939/seedtts-test-en-f5tts-maskgct-outputs", "712162a2a21a363dbc660203ce9ebd78090b5d0f"),
}


def get(key, files):
    repo, rev = REPOS[key]
    for f in files:
        print(key, hf_hub_download(repo, f, repo_type="dataset", revision=rev, local_dir=os.path.join(OUT, key)), flush=True)


def main(which):
    if "f5mg" in which:
        from huggingface_hub import HfApi

        get("f5mg", [s.rfilename for s in HfApi().dataset_info(REPOS["f5mg"][0], revision=REPOS["f5mg"][1]).siblings
                     if s.rfilename.endswith(".wav")])
    if "elacc" in which:
        get("elacc", ["metadata.csv"])
        rows = list(csv.DictReader(open(os.path.join(OUT, "elacc", "metadata.csv"), encoding="utf-8")))
        per = {}
        for r in rows:  # 6 clips per voice, the same ones every run
            per.setdefault(r["speaker_name"], []).append(r["file_name"])
        get("elacc", [f for v in sorted(per) for f in sorted(per[v])[:6]])
    if "el4" in which:
        get("el4", ["LICENSE"] + [f"raw/audio-{i:05d}.tar" for i in range(10)])  # 10 of 17 tars
    if "eluk" in which:
        get("eluk", ["elevenlabs_dataset.zip"])
    if "asv5" in which:
        get("asv5", ["LICENSE.txt"] + [f"data/test-{i:05d}-of-00200.parquet" for i in (0, 50)])


if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", r"D:\Downloads\LiveLens_app_v2\hf_cache")
    main(sys.argv[1:] or ["f5mg", "elacc", "el4", "eluk", "asv5"])
