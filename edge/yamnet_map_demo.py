"""
Map YAMNet predictions to simple SPD labels.

FAST demo path:
- Download a pretrained yamnet.tflite
- Run it on a WAV
- Map the top class to: traffic/voices/impact/hum (heuristic)
"""

import argparse
import csv
import numpy as np

from edge_audio_spd_mini.features.audio_io import load_wav


def load_labels_csv(path: str) -> dict[int, str]:
    # yamnet_class_map.csv columns: index, mid, display_name
    labels = {}
    with open(path, "r", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r, None)  # header
        for row in r:
            if not row:
                continue
            labels[int(row[0])] = row[2]
    return labels


def load_interpreter(model_path: str):
    try:
        import tflite_runtime.interpreter as tflite
        Interpreter = tflite.Interpreter
    except Exception:
        from tensorflow.lite.python.interpreter import Interpreter

    interp = Interpreter(model_path=model_path)
    interp.allocate_tensors()
    return interp


def map_to_spd(yamnet_label: str) -> str:
    s = yamnet_label.lower()

    if any(k in s for k in ["traffic", "car", "bus", "motorcycle", "vehicle", "engine", "siren"]):
        return "traffic"
    if any(k in s for k in ["speech", "talking", "conversation", "voice", "shout", "whisper"]):
        return "voices"
    if any(k in s for k in ["footstep", "knock", "bang", "impact", "thump", "hammer", "door slam", "door"]):
        return "impact"
    if any(k in s for k in ["hum", "air conditioning", "fan", "hvac", "refrigerator", "buzz"]):
        return "hum"

    return "unknown"


def pad_or_trim_wave(x: np.ndarray, target_len: int) -> np.ndarray:
    x = x.astype(np.float32)
    if len(x) < target_len:
        return np.pad(x, (0, target_len - len(x)))
    return x[:target_len]


def main(model_path: str, wav_path: str, labels_csv: str | None = None):
    labels = load_labels_csv(labels_csv) if labels_csv else None

    x, sr = load_wav(wav_path, target_sr=16000)

    interp = load_interpreter(model_path)
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    # Determine target waveform length expected by this TFLite model
    # Common shapes: [15600] or [1, 15600]
    if len(inp["shape"]) == 1:
        target = int(inp["shape"][0])
    else:
        target = int(inp["shape"][1])

    if target <= 0:
        target = 15600

    x = pad_or_trim_wave(x, target)

    # Set input
    if len(inp["shape"]) == 1:
        interp.set_tensor(inp["index"], x)
    else:
        interp.set_tensor(inp["index"], x[None, :])

    # Run inference
    interp.invoke()

    scores = interp.get_tensor(out["index"])
    scores = scores[0] if scores.ndim > 1 else scores

    top = int(np.argmax(scores))
    top_score = float(scores[top])

    if labels is not None:
        yamnet_label = labels.get(top, f"index_{top}")
        spd_label = map_to_spd(yamnet_label)
        print(f"Top: {yamnet_label}  score={top_score:.3f}")
        print(f"Mapped SPD label: {spd_label}")
    else:
        print(f"Top index: {top}  score={top_score:.3f}")
        print("Tip: pass --labels yamnet_class_map.csv to print real class names.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to yamnet.tflite")
    ap.add_argument("--input", required=True, help="Path to WAV")
    ap.add_argument("--labels", default=None, help="Path to yamnet_class_map.csv (optional)")
    args = ap.parse_args()

    main(args.model, args.input, args.labels)
