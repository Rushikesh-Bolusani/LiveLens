"""Audio + video fusion. Weights must be tuned on dev data only (see plan, Section 7.5)."""

W_VIDEO = 0.6  # shortcut: untuned guess; replace with the dev-set value from the 2x2 evaluation


def fuse(video, audio, w_video=W_VIDEO):
    """Returns (score, note). Falls back to whichever signal exists and says so."""
    if video is None and audio is None:
        return None, "nothing to judge"
    if audio is None:
        return video, "video only (no audio)"
    if video is None:
        return audio, "audio only"
    return w_video * video + (1 - w_video) * audio, "video + audio"
