import numpy as np
from pathlib import Path


def _load_labels(path="model/labels.txt"):
    p = Path(path)
    if not p.exists():
        return ["traffic", "impact", "voices", "hum"]
    return [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


LABELS = _load_labels()


def load_interpreter(model_path="model/model.tflite"):
    """Load TFLite interpreter on Mac (tensorflow) or Linux (tflite-runtime)."""
    try:
        import tflite_runtime.interpreter as tflite
        Interpreter = tflite.Interpreter
    except Exception:
        from tensorflow.lite.python.interpreter import Interpreter
    interp = Interpreter(model_path=model_path)
    interp.allocate_tensors()
    return interp


def _pad_or_trim_time(mel_tf: np.ndarray, target_T: int) -> np.ndarray:
    """
    Ensure mel_tf has exactly target_T frames along axis 0.
    mel_tf shape: (T, F)
    """
    T, F = mel_tf.shape
    if T == target_T:
        return mel_tf
    if T > target_T:
        return mel_tf[:target_T, :]
    # Pad by repeating last frame
    pad = np.repeat(mel_tf[-1:, :], target_T - T, axis=0)
    return np.vstack([mel_tf, pad])


def predict_mel(interpreter, mel_tf: np.ndarray):
    """
    mel_tf: (T, F) log-mel spectrogram -> returns (label, confidence, probs)
    Automatically matches model input shape (pads/trims T, checks F).
    """
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    expected_shape = inp["shape"]  # e.g. (1, 96, 64, 1)
    mel_tf = np.asarray(mel_tf, dtype=np.float32)

    if mel_tf.ndim != 2:
        raise ValueError(f"mel_tf must be 2D (T, F). Got shape {mel_tf.shape}")

    # Infer expected T and F from model input shape
    # Common cases:
    #   (1, T, F, 1)  -> CNN with channel dim
    #   (1, T, F)     -> no channel dim
    # Some models may have -1 for dynamic dims; handle that too.
    if len(expected_shape) == 4:
        _, T_exp, F_exp, C_exp = expected_shape
        has_channel = True
    elif len(expected_shape) == 3:
        _, T_exp, F_exp = expected_shape
        C_exp = None
        has_channel = False
    else:
        raise ValueError(f"Unsupported model input rank: {len(expected_shape)} shape={expected_shape}")

    # If model has dynamic T (=-1), just keep current T. Otherwise match it.
    if T_exp != -1:
        mel_tf = _pad_or_trim_time(mel_tf, int(T_exp))

    # If model has dynamic F (rare), skip check; else enforce
    if F_exp != -1 and mel_tf.shape[1] != int(F_exp):
        raise ValueError(
            f"Mel bins mismatch: got F={mel_tf.shape[1]} but model expects F={int(F_exp)}. "
            f"Check n_mels in mel_features.py."
        )

    # Build input tensor in expected layout
    if has_channel:
        # If channel dim is specified and not 1, you likely have a different model layout
        if C_exp not in (-1, 1):
            raise ValueError(f"Unexpected channel count in model input: {C_exp}")
        x = mel_tf[None, :, :, None]  # (1, T, F, 1)
    else:
        x = mel_tf[None, :, :]        # (1, T, F)

    interpreter.set_tensor(inp["index"], x)
    interpreter.invoke()

    probs = interpreter.get_tensor(out["index"])[0]
    idx = int(np.argmax(probs))

    # Safety: if LABELS doesn't match number of outputs, fall back gracefully
    label = LABELS[idx] if idx < len(LABELS) else f"class_{idx}"
    return label, float(probs[idx]), probs
