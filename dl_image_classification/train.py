from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import tensorflow as tf

from .data import load_cifar10
from .model import build_cnn


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 64
    epochs: int = 5
    learning_rate: float = 1e-3
    out_dir: str = "artifacts/run"


def train(cfg: TrainConfig) -> dict:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_ds, test_ds = load_cifar10(batch_size=cfg.batch_size)
    model = build_cnn()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    ckpt_path = out / "checkpoint.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt_path), save_best_only=True, monitor="val_accuracy", mode="max"),
    ]

    hist = model.fit(train_ds, validation_data=test_ds, epochs=cfg.epochs, callbacks=callbacks, verbose=2)

    # Load best checkpoint before export
    best_model = tf.keras.models.load_model(str(ckpt_path))
    export_dir = out / "saved_model"
    best_model.export(str(export_dir))

    metrics = {
        "final_train_accuracy": float(hist.history["accuracy"][-1]),
        "final_val_accuracy": float(hist.history["val_accuracy"][-1]),
        "epochs": int(cfg.epochs),
        "batch_size": int(cfg.batch_size),
        "learning_rate": float(cfg.learning_rate),
        "saved_model": str(export_dir),
    }

    (out / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
