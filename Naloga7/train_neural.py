import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from serving.image import prepare_image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ARTIFACTS = HERE / "models"
WINDOW = 186
SHAPE_LABELS = ("circle", "square", "triangle")
IMAGE_SIZE = (28, 28)


class EpochLog(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        print(f"Epoha {epoch + 1:2d} | val_loss = {logs['val_loss']:.6f}", flush=True)


def dataset(x, y, batch_size, seed=None):
    data = tf.data.Dataset.from_tensor_slices((x, y))
    if seed is not None:
        data = data.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
    return data.batch(batch_size).prefetch(1)


def train_stands():
    keras.utils.set_random_seed(42)
    data = pd.read_csv(REPO / "Naloga5" / "mbajk.csv", parse_dates=["date"])
    series = data.sort_values("date")[["available_bike_stands"]].to_numpy(dtype=np.float32)
    test_start = len(series) - 1302
    validation_start = test_start - int(test_start * 0.2)
    scaler = MinMaxScaler().fit(series[:validation_start])
    scaled = scaler.transform(series)
    x = np.lib.stride_tricks.sliding_window_view(scaled[:, 0], WINDOW)[:-1, :, None]
    y = scaled[WINDOW:, 0]
    train_end = validation_start - WINDOW
    val_end = test_start - WINDOW

    model = keras.Sequential(
        [
            layers.Input(shape=(WINDOW, 1)),
            layers.SimpleRNN(32, return_sequences=True),
            layers.SimpleRNN(32),
            layers.Dense(16, activation="relu"),
            layers.Dense(1),
        ],
        name="bike_stands_simple_rnn",
    )
    model.compile(optimizer="adam", loss="mse")
    history = model.fit(
        dataset(x[:train_end], y[:train_end], 128, seed=42),
        validation_data=dataset(x[train_end:val_end], y[train_end:val_end], 128),
        shuffle=False,
        epochs=50,
        callbacks=[
            EpochLog(),
            keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        ],
        verbose=0,
    )
    predictions = model.predict(x[val_end:], batch_size=128, verbose=0)
    values = scaler.inverse_transform(predictions).ravel()
    actual = series[test_start:, 0]
    model.save(ARTIFACTS / "stands.keras")
    joblib.dump({"scaler": scaler, "window": WINDOW}, ARTIFACTS / "stands.joblib")
    return {
        "test_size": len(actual),
        "mae": mean_absolute_error(actual, values),
        "mse": mean_squared_error(actual, values),
        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
    }


def train_shapes():
    keras.utils.set_random_seed(1234)
    folders = REPO / "Naloga4" / "shapes"
    images, labels = [], []
    for label, name in enumerate(SHAPE_LABELS):
        for path in sorted((folders / f"{name}s").glob("*.png")):
            images.append(prepare_image(path.read_bytes(), IMAGE_SIZE).numpy())
            labels.append(label)
    x, y = np.stack(images), np.asarray(labels, dtype=np.int32)
    fit_ids, val_ids = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=1234
    )
    augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomTranslation(0.06, 0.06, fill_mode="constant", fill_value=1.0),
        ],
        name="augmentation",
    )
    model = keras.Sequential(
        [
            layers.Input(shape=(*IMAGE_SIZE, 1)),
            augmentation,
            layers.Conv2D(16, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dropout(0.25),
            layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
            layers.Dense(3, activation="softmax"),
        ],
        name="shapes_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.002),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    history = model.fit(
        dataset(x[fit_ids], y[fit_ids], 16, seed=1234),
        validation_data=dataset(x[val_ids], y[val_ids], 16),
        shuffle=False,
        epochs=50,
        callbacks=[
            EpochLog(),
            keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        ],
        verbose=0,
    )
    predictions = model.predict(x[val_ids], batch_size=16, verbose=0).argmax(axis=1)
    model.save(ARTIFACTS / "shapes.keras")
    (ARTIFACTS / "shapes.json").write_text(
        json.dumps({"size": IMAGE_SIZE, "labels": SHAPE_LABELS}, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "validation_size": len(val_ids),
        "validation_accuracy": accuracy_score(y[val_ids], predictions),
        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ponovno učenje nevronskih modelov.")
    parser.add_argument("model", choices=["shapes", "stands", "all"], default="all", nargs="?")
    selection = parser.parse_args().model
    ARTIFACTS.mkdir(exist_ok=True)
    for name, train in (("shapes", train_shapes), ("stands", train_stands)):
        if selection in (name, "all"):
            result = train()
            print(json.dumps({name: result}, indent=2), flush=True)
