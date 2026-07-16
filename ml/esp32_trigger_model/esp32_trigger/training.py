import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import LABEL_TO_ID, build_datasets
from .export import export_c_array_header, export_tflite_models
from .models import build_model


class FileLevelModel(tf.keras.Model):
    """Apply a window classifier and aggregate its valid window scores."""

    def __init__(self, window_model, aggregation="max"):
        super().__init__(name="file_level_cry_detector")
        self.window_model = window_model
        self.aggregation = aggregation

    def call(self, inputs, training=False):
        windows, valid_window_mask = inputs
        shape = tf.shape(windows)
        flat_windows = tf.reshape(
            windows,
            tf.concat([tf.constant([-1], dtype=shape.dtype), shape[2:]], axis=0),
        )
        flat_mask = tf.reshape(valid_window_mask, [-1])
        valid_windows = tf.boolean_mask(flat_windows, flat_mask)
        valid_scores = self.window_model(valid_windows, training=training)

        file_ids = tf.repeat(tf.range(shape[0]), shape[1])
        valid_file_ids = tf.boolean_mask(file_ids, flat_mask)
        flat_scores = tf.reshape(valid_scores, [-1])
        if self.aggregation == "max":
            file_scores = tf.math.unsorted_segment_max(
                flat_scores,
                valid_file_ids,
                shape[0],
            )
        elif self.aggregation == "linear_softmax":
            numerator = tf.math.unsorted_segment_sum(
                tf.square(flat_scores), valid_file_ids, shape[0]
            )
            denominator = tf.math.unsorted_segment_sum(
                flat_scores, valid_file_ids, shape[0]
            )
            file_scores = numerator / tf.maximum(denominator, 1e-7)
        else:
            raise ValueError(f"Unsupported file aggregation: {self.aggregation}")
        return file_scores[:, tf.newaxis]


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _compute_class_weights(train_df):
    counts = train_df["label_id"].value_counts().to_dict()
    total = sum(counts.values())
    return {
        0: total / (2.0 * counts.get(0, 1)),
        1: total / (2.0 * counts.get(1, 1)),
    }


def _resolve_class_weights(config, train_df):
    mode = config["training"].get("class_weighting", "balanced")
    if mode in (None, "none"):
        return None

    if mode == "balanced":
        return _compute_class_weights(train_df)

    if mode == "manual":
        raw_weights = config["training"].get("class_weights")
        if not isinstance(raw_weights, dict) or not raw_weights:
            raise ValueError(
                "Manual class weighting requires a non-empty training.class_weights mapping."
            )

        class_weight = {}
        for label, label_id in LABEL_TO_ID.items():
            if label not in raw_weights:
                raise ValueError(f"Missing manual class weight for label: {label}")
            class_weight[label_id] = float(raw_weights[label])
        return class_weight

    raise ValueError(f"Unsupported class_weighting mode: {mode}")


def run_training(config):
    _set_seed(int(config["seed"]))

    datasets = build_datasets(config)
    train_ds = datasets["train_ds"]
    val_ds = datasets["val_ds"]
    test_ds = datasets["test_ds"]

    sample_batch = next(iter(train_ds.take(1)))
    sample_windows, sample_mask = sample_batch[0]
    input_shape = tuple(sample_windows.shape[2:])
    initial_model_path = config["training"].get("initial_model_path")
    if initial_model_path:
        initial_model_path = Path(initial_model_path)
        if not initial_model_path.exists():
            raise FileNotFoundError(f"Initial model does not exist: {initial_model_path}")
        window_model = tf.keras.models.load_model(initial_model_path)
        if tuple(window_model.input_shape[1:]) != input_shape:
            raise ValueError(
                f"Initial model input {window_model.input_shape[1:]} does not match dataset {input_shape}."
            )
    else:
        window_model = build_model(input_shape, config)
    file_model = FileLevelModel(
        window_model,
        aggregation=config["training"].get("file_aggregation", "max"),
    )
    file_model((sample_windows, sample_mask))
    optimizer_kwargs = {
        "learning_rate": float(config["training"]["learning_rate"]),
    }
    if config["training"].get("gradient_clipnorm") is not None:
        optimizer_kwargs["clipnorm"] = float(config["training"]["gradient_clipnorm"])
    file_model.compile(
        optimizer=tf.keras.optimizers.Adam(**optimizer_kwargs),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.AUC(name="pr_auc", curve="PR"),
        ],
    )

    output_dir = Path(config["export"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = output_dir / "best_model.keras"
    file_checkpoint_path = output_dir / "best_file_model.weights.h5"
    label_map_path = output_dir / "label_map.json"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(file_checkpoint_path),
            monitor="val_pr_auc",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_pr_auc",
            patience=int(config["training"]["early_stopping_patience"]),
            mode="max",
            restore_best_weights=True,
            min_delta=float(config["training"]["min_delta"]),
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_pr_auc",
            factor=0.5,
            patience=int(config["training"]["reduce_lr_patience"]),
            mode="max",
            min_delta=float(config["training"]["min_delta"]),
        ),
        tf.keras.callbacks.CSVLogger(str(output_dir / "training_log.csv")),
    ]

    class_weight = _resolve_class_weights(config, datasets["train_df"])

    history = file_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=int(config["training"]["epochs"]),
        callbacks=callbacks,
        class_weight=class_weight,
    )

    # Ensure export uses the best validation checkpoint even when all epochs run.
    file_model.load_weights(file_checkpoint_path)
    window_model.save(best_model_path)
    window_model.save(output_dir / "final_model.keras")
    label_map_path.write_text(json.dumps({"non_cry": 0, "cry": 1}, indent=2))

    evaluation = None
    if test_ds is not None:
        evaluation = file_model.evaluate(test_ds, return_dict=True)
        (output_dir / "test_metrics.json").write_text(json.dumps(evaluation, indent=2))

    tflite_paths = export_tflite_models(
        window_model,
        datasets["representative_window_ds"],
        config["export"],
    )
    c_header_path = export_c_array_header(
        tflite_paths["int8_tflite_path"],
        output_dir / config["export"]["c_header_name"],
        config["export"]["c_array_name"],
    )

    return {
        "datasets": datasets,
        "model": window_model,
        "file_model": file_model,
        "history": history,
        "best_model_path": best_model_path,
        "evaluation": evaluation,
        "float_tflite_path": tflite_paths["float_tflite_path"],
        "int8_tflite_path": tflite_paths["int8_tflite_path"],
        "c_header_path": c_header_path,
        "output_dir": output_dir,
    }
