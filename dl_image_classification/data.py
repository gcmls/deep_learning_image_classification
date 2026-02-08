from __future__ import annotations

import tensorflow as tf


def load_cifar10(batch_size: int = 64):
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    y_train = y_train.squeeze().astype("int32")
    y_test = y_test.squeeze().astype("int32")

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(20000).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return train_ds, test_ds
