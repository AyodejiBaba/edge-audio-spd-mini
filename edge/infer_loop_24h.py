import time
import psutil
import sounddevice as sd
import numpy as np

from edge_audio_spd_mini.features.mel_features import compute_mel_spectrogram
from edge_audio_spd_mini.edge.infer_tflite import load_interpreter, predict_mel
from edge_audio_spd_mini.edge.logger import log_event
from edge_audio_spd_mini.edge.spd_score import update_spd_score

# ---- Config ----
SR = 16000
SECONDS = 1.0
SLEEP = 0.5

MAX_T = 96
N_MELS = 64  # must match what your model expects


def pad_or_trim_mel(mel: np.ndarray) -> np.ndarray:
    # mel shape: (T, F)
    T, F = mel.shape
    if T < MAX_T:
        pad = np.zeros((MAX_T - T, F), dtype=np.float32)
        mel = np.vstack([mel, pad])
    else:
        mel = mel[:MAX_T, :]
    return mel.astype(np.float32)


def record_chunk() -> np.ndarray:
    x = sd.rec(int(SR * SECONDS), samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    return x[:, 0]


def main(model_path: str = "model/model.tflite"):
    # Path B: load model
    interpreter = load_interpreter(model_path=model_path)

    p = psutil.Process()
    start = time.time()
    score = 100.0

    print("24h inference loop started (Ctrl+C to stop).")
    print("Loaded TFLite model:", model_path)

    try:
        while True:
            x = record_chunk()

            mel = compute_mel_spectrogram(x, sr=SR, n_mels=N_MELS)
            mel = pad_or_trim_mel(mel)

            label, conf, _ = predict_mel(interpreter, mel)

            mem_mb = p.memory_info().rss / (1024**2)

            score = update_spd_score(score, label, conf)
            log_event(label, conf, score, mem_mb)

            print(f"{label:12s} conf={conf:.2f} spd={score:5.1f} mem={mem_mb:.1f}MB")

            time.sleep(SLEEP)

            if time.time() - start > 24 * 3600:
                break

    except KeyboardInterrupt:
        print("\nStopped by user. Logs saved.")


if __name__ == "__main__":
    main()
