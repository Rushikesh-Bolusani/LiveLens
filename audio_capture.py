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
        from voice import to_mono16k

        with dev.recorder(samplerate=48000, channels=2) as rec:  # native rate: Windows' own 16 kHz conversion is poorer
            x = rec.record(numframes=int(seconds * 48000)).mean(1)
        return to_mono16k(x, 48000), SR  # same resampler as the loopback training/test recordings
    except Exception:
        return None, SR
