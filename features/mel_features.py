import numpy as np
from scipy.signal import stft

def hz_to_mel(hz): 
    return 2595 * np.log10(1 + hz / 700)

def mel_to_hz(mel): 
    return 700 * (10**(mel / 2595) - 1)

def mel_filterbank(sr: int, n_fft: int, n_mels: int = 64, fmin: int = 50, fmax: int = 8000):
    fmax = min(fmax, sr / 2)
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = bins[i], bins[i+1], bins[i+2]
        if right <= left:
            continue
        for j in range(left, center):
            if 0 <= j < fb.shape[1]:
                fb[i, j] = (j - left) / max(1, (center - left))
        for j in range(center, right):
            if 0 <= j < fb.shape[1]:
                fb[i, j] = (right - j) / max(1, (right - center))
    return fb

def compute_mel_spectrogram(x: np.ndarray, sr: int = 16000, n_fft: int = 512, hop: int = 160, n_mels: int = 64):
    """Return normalized log-mel spectrogram shaped (T, n_mels)."""
    _, _, Z = stft(
        x, fs=sr, nperseg=n_fft, noverlap=n_fft-hop,
        window="hann", padded=False, boundary=None
    )
    S = (np.abs(Z) ** 2).astype(np.float32)  # power spectrogram (F, T)
    fb = mel_filterbank(sr, n_fft, n_mels=n_mels)
    mel = (fb @ S).astype(np.float32)        # (n_mels, T)
    mel = np.log(mel + 1e-6)
    mel = (mel - mel.mean()) / (mel.std() + 1e-6)
    return mel.T  # (T, n_mels)
