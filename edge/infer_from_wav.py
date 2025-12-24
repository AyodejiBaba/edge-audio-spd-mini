import sys
# from features.audio_io import load_wav
# from features.mel_features import compute_mel_spectrogram

from edge_audio_spd_mini.features.audio_io import load_wav
from edge_audio_spd_mini.features.mel_features import compute_mel_spectrogram

from edge.infer_tflite import load_interpreter, predict_mel

def main(path: str, model_path="model/model.tflite"):
    x, sr = load_wav(path, target_sr=16000)
    mel = compute_mel_spectrogram(x, sr=sr)
    interpreter = load_interpreter(model_path=model_path)
    label, conf, probs = predict_mel(interpreter, mel)
    print(f"Input: {path}")
    print(f"Prediction: {label} (confidence={conf:.2f})")
    print("Probs:", [f"{p:.2f}" for p in probs])

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python edge/infer_from_wav.py <path.wav> [model_path]")
        sys.exit(1)
    model = sys.argv[2] if len(sys.argv) > 2 else "model/model.tflite"
    main(sys.argv[1], model_path=model)
