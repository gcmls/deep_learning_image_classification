from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from .data import load_cifar10


def evaluate(run_dir: str) -> dict:
    run = Path(run_dir)
    model_dir = run / "saved_model"
    model = tf.saved_model.load(str(model_dir))

    # Keras export provides a serving signature
    infer = model.signatures["serving_default"]

    _, test_ds = load_cifar10(batch_size=128)

    y_true = []
    y_pred = []

    for x, y in test_ds:
        out = infer(tf.constant(x))
        # exported model outputs a dict, fetch first tensor
        logits = list(out.values())[0].numpy()
        preds = np.argmax(logits, axis=1)
        y_true.extend(y.numpy().tolist())
        y_pred.extend(preds.tolist())

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    acc = float((y_true == y_pred).mean())

    # Confusion matrix
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    fig = plt.figure()
    plt.imshow(cm)
    plt.title("Confusion matrix")
    plt.xlabel("predicted")
    plt.ylabel("true")
    plt.tight_layout()
    fig_path = run / "confusion_matrix.png"
    plt.savefig(fig_path, dpi=160)
    plt.close(fig)

    metrics = {"accuracy": acc, "confusion_matrix_path": str(fig_path)}
    (run / "eval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
