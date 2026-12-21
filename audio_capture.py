"""Record the audio that is playing (system loopback) or the microphone. Not tested without a sound device.
Windows: soundcard can open the default speaker as a loopback microphone. macOS needs a virtual device (BlackHole).
Linux: pick the PulseAudio monitor source."""
import numpy as np

SR = 16000


def record(seconds, loopback=True):
    """Returns (float32 mono samples, sample rate), or (None, SR) if no audio device is available."""
    try:
        import soundcard as sc

        dev = sc.get_microphone(sc.default_speaker().name, include_loopback=True) if loopback else sc.default_microphone()
        with dev.recorder(samplerate=SR, channels=1) as rec:
            return rec.record(numframes=int(seconds * SR))[:, 0].astype(np.float32), SR
    except Exception:
        return None, SR
