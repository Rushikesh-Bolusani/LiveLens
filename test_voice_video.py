import numpy as np
import pytest
import voice, video, fusion
from livelens import Monitor

def test_chunks_lengths():
    n = voice.NB_SAMP
    assert voice.chunks(np.zeros(0, "float32")) == []
    assert [len(c) for c in voice.chunks(np.ones(100, "float32"))] == [n]          # short clip is tiled to one chunk
    assert len(voice.chunks(np.ones(2 * n, "float32"))) == 2                       # exact multiples
    assert len(voice.chunks(np.ones(2 * n + n // 4, "float32"))) == 2              # small tail dropped
    assert len(voice.chunks(np.ones(2 * n + n // 2, "float32"))) == 3              # big tail kept

def test_to_mono16k():
    st = np.stack([np.ones(32000), np.zeros(32000)], axis=1).astype("float32")
    out = voice.to_mono16k(st, 32000)
    assert out.ndim == 1 and abs(len(out) - 16000) <= 2 and abs(out.mean() - 0.5) < 0.05

def test_silence_is_not_judged():
    assert voice.score_voice(np.zeros(voice.NB_SAMP, "float32")) is None

@pytest.mark.parametrize("name", ["AASIST-L", "AASIST"])
def test_real_weights_load_and_score_in_range(name):
    x = np.random.default_rng(1).normal(0, 0.1, voice.NB_SAMP * 2).astype("float32")
    s = voice.score_chunks(x, name)
    assert len(s) == 2 and all(0 <= v <= 1 for v in s)
    assert s == voice.score_chunks(x, name)  # deterministic in eval mode

def test_clip_score_topk_catches_short_fake_segment():
    scores = [0.1] * 17 + [0.95, 0.95, 0.95]
    assert video.clip_score(scores) > 0.9 and np.mean(scores) < 0.25
    assert video.clip_score([None, None]) is None

def test_sample_frames_count(tmp_path):
    import cv2
    p = str(tmp_path / "t.mp4")
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for _ in range(50): w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    assert len(list(video.sample_frames(p, fps=1))) == 5  # 5 s clip at 1 frame per second

def test_fusion_and_no_audio_fallback():
    assert fusion.fuse(0.8, None) == (0.8, "video only (no audio)")
    assert fusion.fuse(None, 0.3)[0] == 0.3
    assert fusion.fuse(None, None)[0] is None
    s, note = fusion.fuse(1.0, 0.0, w_video=0.6)
    assert abs(s - 0.6) < 1e-9 and note == "video + audio"

def test_voice_mode_in_monitor_with_no_audio_device():
    m = Monitor("voice", None, lambda r: (None, 16000), {"voice": lambda clip: None if clip[0] is None else 0.9})
    assert m.step()[0] is None and m.summary() == "No scores yet."


def test_to_mono16k_matches_librosa():
    librosa = pytest.importorskip("librosa")
    import numpy as np

    from voice import to_mono16k

    rng = np.random.default_rng(1)
    for sr, n in ((48000, 192007), (44100, 1000), (22050, 7)):
        x = (rng.standard_normal(n) * 0.3).astype(np.float32)
        assert np.array_equal(to_mono16k(x, sr), librosa.resample(x, orig_sr=sr, target_sr=16000))
