from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, Tuple, Union

import numpy as np
import tensorflow as tf
from PIL import Image


CLASS_NAMES = ("NORMAL", "PNEUMONIA")
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best_model.keras"


def _load_model() -> tf.keras.Model:
    try:
        model = tf.keras.models.load_model(str(MODEL_PATH))
        print("✅ Model loaded successfully")
        return model
    except Exception as e:
        raise RuntimeError(f"❌ Model loading failed: {e}")


MODEL = _load_model()


def _preprocess(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB")
    image = image.resize((224, 224))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_image(file: Union[str, Path, BinaryIO]) -> Tuple[str, float]:
    try:
        image = Image.open(file)
    except Exception as e:
        raise ValueError(f"Invalid image: {e}")

    x = _preprocess(image)

    preds = MODEL.predict(x, verbose=0)
    prob = float(np.squeeze(preds))

    prob = max(0.0, min(1.0, prob))

    if prob >= 0.5:
        return "PNEUMONIA", prob
    else:
        return "NORMAL", 1.0 - prob


# 🔥 IMPORTANT (required for Grad-CAM)
def get_model():
    return MODEL