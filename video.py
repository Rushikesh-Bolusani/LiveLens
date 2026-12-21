"""Video mode helpers: frame sampling and clip-level aggregation. Per-frame scores come from the image detector."""
import numpy as np

TOPK = 3  # shortcut: fixed k for the top-k mean; tune on dev data


def sample_frames(path, fps=1.0):
    """Yield (time_s, RGB array) about `fps` per second from a video file (used for evaluation, not live capture)."""
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {path}")
    src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step, i = max(1, round(src / fps)), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield i / src, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()


def clip_score(frame_scores, k=TOPK):
    """Headline clip score = max(mean, top-k mean): the top-k term catches a short fake segment inside a long clip.
    None when there are no scores."""
    s = np.asarray([x for x in frame_scores if x is not None], dtype=float)
    if s.size == 0:
        return None
    return float(max(s.mean(), np.sort(s)[-k:].mean()))
