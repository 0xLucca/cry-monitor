import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import LABEL_TO_ID, build_datasets
from .export import export_c_array_header, export_tflite_models
from .models import build_model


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

    sample_batch, _ = next(iter(train_ds.take(1)))
    input_shape = tuple(sample_batch.shape[1:])
    model = build_model(input_shape, config)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(config["training"]["learning_rate"])),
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
    label_map_path = output_dir / "label_map.json"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_pr_auc",
            mode="max",
            save_best_only=True,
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

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=int(config["training"]["epochs"]),
        callbacks=callbacks,
        class_weight=class_weight,
    )

    model.save(output_dir / "final_model.keras")
    label_map_path.write_text(json.dumps({"non_cry": 0, "cry": 1}, indent=2))

    evaluation = None
    if test_ds is not None:
        evaluation = model.evaluate(test_ds, return_dict=True)
        (output_dir / "test_metrics.json").write_text(json.dumps(evaluation, indent=2))

    tflite_paths = export_tflite_models(model, train_ds, config["export"])
    c_header_path = export_c_array_header(
        tflite_paths["int8_tflite_path"],
        output_dir / config["export"]["c_header_name"],
        config["export"]["c_array_name"],
    )

    return {
        "datasets": datasets,
        "model": model,
        "history": history,
        "best_model_path": best_model_path,
        "evaluation": evaluation,
        "float_tflite_path": tflite_paths["float_tflite_path"],
        "int8_tflite_path": tflite_paths["int8_tflite_path"],
        "c_header_path": c_header_path,
        "output_dir": output_dir,
    }
