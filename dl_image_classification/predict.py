from __future__ import annotations

from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image


LABELS = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]


def load_image(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((32, 32))
    arr = (np.asarray(img).astype("float32") / 255.0)[None, ...]
    return arr


def predict(run_dir: str, image_path: str) -> dict:
    run = Path(run_dir)
    model = tf.saved_model.load(str(run / "saved_model"))
    infer = model.signatures["serving_default"]

    x = load_image(image_path)
    out = infer(tf.constant(x))
    probs = list(out.values())[0].numpy()[0]
    idx = int(np.argmax(probs))
    return {"label": LABELS[idx], "probability": float(probs[idx])}
