import sounddevice as sd
import numpy as np

from edge_audio_spd_mini.features.mel_features import compute_mel_spectrogram
from edge_audio_spd_mini.edge.infer_tflite import load_interpreter, predict_mel


# -----------------------------
# Audio settings
# -----------------------------
SR = 16000        # sample rate (Hz)
SECONDS = 1.0     # chunk length


# -----------------------------
# Audio capture
# -----------------------------
def record_chunk() -> np.ndarray:
    """Record one audio chunk from the default microphone."""
    x = sd.rec(
        int(SR * SECONDS),
        samplerate=SR,
        channels=1,
        dtype="float32",
        blocking=True
    )
    return x[:, 0]


# -----------------------------
# Main inference loop
# -----------------------------
def main(model_path: str = "model/model.tflite"):
    interpreter = load_interpreter(model_path=model_path)

    print("Listening from microphone…  (Ctrl+C to stop)")
    print("---------------------------------------------")

    try:
        while True:
            # 1. Record audio
            x = record_chunk()

            # 2. Compute features
            mel = compute_mel_spectrogram(x, sr=SR)

            # 3. Run inference
            label, confidence, _ = predict_mel(interpreter, mel)

            # 4. Display result
            print(f"{label:<12s}  {confidence:.2f}")

    except KeyboardInterrupt:
        print("\nStopped by user.")


# -----------------------------
# Entry point
# -----------------------------
if __name__ == "__main__":
    main()
