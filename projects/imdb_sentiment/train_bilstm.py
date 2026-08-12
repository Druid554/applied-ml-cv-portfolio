"""Train and evaluate a leakage-safe Bidirectional LSTM on IMDB reviews."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


SEED = 42


def prepare_dataset(dataset, *, batch_size: int, training: bool, quick_batches: int | None):
    import tensorflow as tf

    if quick_batches:
        dataset = dataset.take(quick_batches * batch_size)
    if training:
        dataset = dataset.shuffle(10_000, seed=SEED, reshuffle_each_iteration=True)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_model(vectoriser, *, max_tokens: int, embedding_dim: int):
    import tensorflow as tf

    return tf.keras.Sequential(
        [
            tf.keras.Input(shape=(), dtype=tf.string, name="review"),
            vectoriser,
            tf.keras.layers.Embedding(max_tokens, embedding_dim, mask_zero=True),
            tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64, return_sequences=True)),
            tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ],
        name="imdb_bilstm",
    )


def run(args: argparse.Namespace) -> dict[str, float]:
    import tensorflow as tf
    import tensorflow_datasets as tfds

    tf.keras.utils.set_random_seed(SEED)
    train_raw, validation_raw, test_raw = tfds.load(
        "imdb_reviews",
        split=("train[:80%]", "train[80%:]", "test"),
        as_supervised=True,
    )

    if args.quick_batches:
        adaptation_source = train_raw.take(args.quick_batches * args.batch_size)
    else:
        adaptation_source = train_raw

    vectoriser = tf.keras.layers.TextVectorization(
        max_tokens=args.max_tokens,
        output_mode="int",
        output_sequence_length=args.sequence_length,
        standardize="lower_and_strip_punctuation",
    )
    vectoriser.adapt(adaptation_source.map(lambda text, _label: text).batch(1024))

    train_data = prepare_dataset(
        train_raw,
        batch_size=args.batch_size,
        training=True,
        quick_batches=args.quick_batches,
    )
    validation_data = prepare_dataset(
        validation_raw,
        batch_size=args.batch_size,
        training=False,
        quick_batches=args.quick_batches,
    )
    test_data = prepare_dataset(
        test_raw,
        batch_size=args.batch_size,
        training=False,
        quick_batches=args.quick_batches,
    )

    model = build_model(vectoriser, max_tokens=args.max_tokens, embedding_dim=args.embedding_dim)
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")],
    )
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
    )
    history = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=args.epochs,
        callbacks=[early_stopping],
        verbose=2,
    )

    evaluated = model.evaluate(test_data, return_dict=True, verbose=2)
    metrics = {key: round(float(value), 4) for key, value in evaluated.items()}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save(args.output_dir / "imdb_bilstm.keras")
    (args.output_dir / "history.json").write_text(
        json.dumps(history.history, indent=2), encoding="utf-8"
    )
    (args.output_dir / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=10_000)
    parser.add_argument("--sequence-length", type=int, default=250)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--quick-batches", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
