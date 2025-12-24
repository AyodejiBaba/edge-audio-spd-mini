import numpy as np
import soundfile as sf

def load_wav(path: str, target_sr: int = 16000):
    """Load WAV into mono float32 and resample (simple linear) to target_sr."""
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    if sr != target_sr:
        new_len = int(len(x) * target_sr / sr)
        x = np.interp(
            np.linspace(0, len(x), new_len, endpoint=False),
            np.arange(len(x)),
            x
        ).astype(np.float32)
        sr = target_sr
    return x, sr
