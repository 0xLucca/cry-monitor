#!/usr/bin/env python3
"""Train and evaluate the frozen-YAMNet two-head E1 baseline in Colab."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


TYPE_LABELS = ["belly_pain", "burping", "discomfort", "hungry", "tired"]


@tf.keras.utils.register_keras_serializable(package="cry_analysis")
class MaskedAttentiveStatisticsPooling(tf.keras.layers.Layer):
    """Attention-weighted mean and standard deviation over valid YAMNet frames."""

    def __init__(self, attention_units: int = 128, **kwargs: Any):
        super().__init__(**kwargs)
        self.attention_units = attention_units
        self.projection = tf.keras.layers.Dense(attention_units, activation="tanh")
        self.score = tf.keras.layers.Dense(1)

    def call(self, inputs: list[tf.Tensor]) -> tf.Tensor:
        embeddings, mask = inputs
        logits = tf.squeeze(self.score(self.projection(embeddings)), axis=-1)
        logits = tf.where(mask, logits, tf.cast(-1e9, logits.dtype))
        weights = tf.nn.softmax(logits, axis=1)
        weights = tf.expand_dims(weights, axis=-1)
        mean = tf.reduce_sum(weights * embeddings, axis=1)
        second_moment = tf.reduce_sum(weights * tf.square(embeddings), axis=1)
        variance = tf.maximum(second_moment - tf.square(mean), 1e-6)
        return tf.concat([mean, tf.sqrt(variance)], axis=-1)

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "attention_units": self.attention_units}


@tf.keras.utils.register_keras_serializable(package="cry_analysis")
class MaskedMeanPooling(tf.keras.layers.Layer):
    """Numerically stable mean over valid YAMNet frames."""

    def call(self, inputs: list[tf.Tensor]) -> tf.Tensor:
        embeddings, mask = inputs
        weights = tf.cast(mask, embeddings.dtype)[..., None]
        numerator = tf.reduce_sum(embeddings * weights, axis=1)
        denominator = tf.maximum(tf.reduce_sum(weights, axis=1), 1.0)
        return numerator / denominator


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_embedding_cache(cache_root: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    index = json.loads((cache_root / "cache_index.json").read_text(encoding="utf-8"))
    loaded: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    max_frames = 0
    total = 0
    total_shards = len(index["shards"])
    for shard_number, name in enumerate(index["shards"], start=1):
        with np.load(cache_root / name, allow_pickle=False) as shard:
            ids = shard["example_ids"].copy()
            embeddings = shard["embeddings"].copy()
            mask = shard["mask"].copy()
        if not np.isfinite(embeddings).all():
            bad = int(embeddings.size - np.isfinite(embeddings).sum())
            raise ValueError(
                f"Embedding shard {name} contains {bad} non-finite values. "
                "Rerun precompute_yamnet_embeddings.py to rebuild it."
            )
        if not mask.any(axis=1).all():
            raise ValueError(f"Embedding shard {name} contains an example with no frames")
        max_frames = max(max_frames, embeddings.shape[1])
        total += len(ids)
        loaded.append((ids, embeddings, mask))
        print(
            f"Loaded embedding shard {shard_number}/{total_shards}: "
            f"{len(ids)} examples, {embeddings.shape[1]} frames",
            flush=True,
        )

    values = np.zeros((total, max_frames, 1024), dtype=np.float16)
    masks = np.zeros((total, max_frames), dtype=np.bool_)
    example_ids: list[str] = []
    offset = 0
    for ids, embeddings, mask in loaded:
        end = offset + len(ids)
        values[offset:end, : embeddings.shape[1]] = embeddings
        masks[offset:end, : mask.shape[1]] = mask
        example_ids.extend(ids.tolist())
        offset = end
    if len(example_ids) != len(set(example_ids)):
        raise ValueError("Embedding cache contains duplicate example IDs")
    print(
        f"Embedding cache assembled: shape={values.shape}, "
        f"range=[{float(values.min()):.4f}, {float(values.max()):.4f}]",
        flush=True,
    )
    return values, masks, example_ids


def align_manifest(
    dataset_root: Path,
    cached_ids: list[str],
) -> pd.DataFrame:
    frame = pd.read_csv(dataset_root / "manifest.csv", keep_default_na=False)
    locations = {example_id: index for index, example_id in enumerate(cached_ids)}
    missing = sorted(set(frame["example_id"]) - set(locations))
    extra = sorted(set(locations) - set(frame["example_id"]))
    if missing or extra:
        raise ValueError(
            f"Manifest/cache mismatch: {len(missing)} missing, {len(extra)} extra"
        )
    frame["embedding_index"] = frame["example_id"].map(locations).astype(int)
    print(
        f"Manifest/cache alignment passed for {len(frame)} examples and "
        f"{frame['parent_id'].nunique()} parent IDs",
        flush=True,
    )
    return frame


def build_model(config: dict[str, Any], frame_count: int) -> tf.keras.Model:
    embeddings = tf.keras.Input(
        shape=(frame_count, 1024), name="embeddings", dtype=tf.float32
    )
    mask = tf.keras.Input(shape=(frame_count,), name="mask", dtype=tf.bool)
    pooling = config["model"]["pooling"]
    if pooling == "attentive_statistics":
        pooled = MaskedAttentiveStatisticsPooling(
            config["model"]["attention_units"], name="attentive_statistics"
        )([embeddings, mask])
    elif pooling == "mean":
        pooled = MaskedMeanPooling(name="masked_mean")([embeddings, mask])
    else:
        raise ValueError(f"Unsupported pooling: {pooling}")

    pooled = tf.keras.layers.LayerNormalization(name="embedding_normalization")(pooled)
    shared = tf.keras.layers.Dense(
        config["model"]["hidden_units"], activation="relu", name="shared_dense"
    )(pooled)
    shared = tf.keras.layers.Dropout(config["model"]["dropout"], name="dropout")(
        shared
    )
    cry = tf.keras.layers.Dense(1, activation="sigmoid", name="cry")(shared)
    cry_type = tf.keras.layers.Dense(5, activation="softmax", name="type")(shared)
    model = tf.keras.Model(
        inputs={"embeddings": embeddings, "mask": mask},
        outputs={"cry": cry, "type": cry_type},
        name="yamnet_e1_multitask_head",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=config["training"]["learning_rate"],
            clipnorm=config["training"]["gradient_clipnorm"],
        ),
        loss={
            "cry": tf.keras.losses.BinaryCrossentropy(),
            "type": tf.keras.losses.SparseCategoricalCrossentropy(),
        },
        loss_weights={
            "cry": config["training"]["cry_loss_weight"],
            "type": config["training"]["type_loss_weight"],
        },
        weighted_metrics={
            "cry": [
                tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                tf.keras.metrics.AUC(name="roc_auc"),
                tf.keras.metrics.AUC(name="pr_auc", curve="PR"),
            ],
            "type": [tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
        },
    )
    return model


def balanced_factors(
    labels: np.ndarray,
    active: np.ndarray,
    base_weights: np.ndarray,
    maximum: float,
) -> dict[int, float]:
    counts = {
        int(label): float(base_weights[(labels == label) & active].sum())
        for label in sorted(set(labels[active].tolist()))
    }
    total = sum(counts.values())
    factors = {
        label: min(maximum, total / (len(counts) * count))
        for label, count in counts.items()
        if count > 0
    }
    return factors


def arrays_for_subset(
    frame: pd.DataFrame,
    values: np.ndarray,
    masks: np.ndarray,
    config: dict[str, Any],
    *,
    training: bool,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    indices = frame["embedding_index"].to_numpy(dtype=np.int64)
    inputs = {"embeddings": values[indices], "mask": masks[indices]}
    cry_labels = frame["cry_label"].to_numpy(dtype=np.float32)
    supervision_column = config["data"]["type_supervision_column"]
    type_active = frame[supervision_column].to_numpy(dtype=np.float32) == 1
    raw_type_labels = pd.to_numeric(frame["type_index"], errors="coerce").fillna(-1)
    raw_type_labels = raw_type_labels.to_numpy(dtype=np.int64)
    invalid_supervised = type_active & (
        (raw_type_labels < 0) | (raw_type_labels >= len(TYPE_LABELS))
    )
    if invalid_supervised.any():
        bad = frame.loc[invalid_supervised, ["example_id", "type_index"]].head()
        raise ValueError(
            "A type-supervised example has an invalid class index:\n"
            + bad.to_string(index=False)
        )
    # SparseCategoricalCrossentropy evaluates labels before applying sample weights.
    # Therefore the manifest's -1 placeholder must be changed to a valid index even
    # when its type sample weight is zero, or the masked loss becomes NaN.
    type_labels = np.where(type_active, raw_type_labels, 0).astype(np.int64)
    parent_weight = frame["parent_view_weight"].to_numpy(dtype=np.float32)
    # Prepared-dataset v1 used the source recording as the binary parent even when
    # distinct cry/background windows came from that recording. Each selected binary
    # window is an independent supervised unit; do not split its weight with a
    # different labelled window from the same source recording.
    binary_rows = frame["source_dataset"].to_numpy() == "binary_auxiliary"
    parent_weight[binary_rows] = 1.0
    source_weight = frame["source_dataset"].map(
        config["training"]["source_weights"]
    ).fillna(1.0).to_numpy(dtype=np.float32)

    cry_weight = parent_weight * source_weight
    type_weight = parent_weight * type_active.astype(np.float32)
    if training:
        cap = float(config["training"]["maximum_class_weight"])
        cry_factors = balanced_factors(
            cry_labels.astype(np.int64),
            np.ones(len(frame), dtype=bool),
            cry_weight,
            cap,
        )
        type_factors = balanced_factors(type_labels, type_active, type_weight, cap)
        cry_weight *= np.asarray([cry_factors[int(label)] for label in cry_labels])
        type_weight *= np.asarray(
            [type_factors.get(int(label), 0.0) for label in type_labels]
        )

    targets = {"cry": cry_labels, "type": type_labels}
    sample_weights = {"cry": cry_weight, "type": type_weight}
    return inputs, targets, sample_weights


def aggregate_predictions(
    frame: pd.DataFrame,
    cry_predictions: np.ndarray,
    type_predictions: np.ndarray,
) -> pd.DataFrame:
    working = frame[
        [
            "example_id",
            "source_dataset",
            "source_tier",
            "parent_id",
            "fixed_split",
            "cry_label",
            "type_label",
            "type_index",
            "type_supervision_default",
        ]
    ].copy()
    working = working.rename(columns={"parent_id": "source_parent_id"})
    # Donate-a-Cry derivatives represent views of one weakly labelled recording and
    # are averaged by parent. Binary examples are already selected, strongly labelled
    # one-second windows; aggregating them by source recording can mix cry and no-cry
    # labels. Use the unique example ID as their evaluation unit instead.
    working["parent_id"] = working["source_parent_id"]
    binary_rows = working["source_dataset"] == "binary_auxiliary"
    working.loc[binary_rows, "parent_id"] = working.loc[binary_rows, "example_id"]
    working["cry_score"] = cry_predictions.reshape(-1)
    for index, label in enumerate(TYPE_LABELS):
        working[f"type_score_{label}"] = type_predictions[:, index]
    aggregation: dict[str, str] = {
        "source_tier": "first",
        "source_parent_id": "first",
        "fixed_split": "first",
        "cry_label": "first",
        "type_label": "first",
        "type_index": "first",
        "type_supervision_default": "first",
        "cry_score": "mean",
        **{f"type_score_{label}": "mean" for label in TYPE_LABELS},
    }
    return (
        working.groupby(["source_dataset", "parent_id"], as_index=False)
        .agg(aggregation)
        .reset_index(drop=True)
    )


def threshold_for_recall(labels: np.ndarray, scores: np.ndarray, target: float) -> float:
    if not np.isfinite(scores).all():
        raise ValueError("Cannot calibrate threshold from non-finite cry scores")
    positive_scores = np.sort(scores[labels == 1])
    if not len(positive_scores):
        raise ValueError("Cannot calibrate a recall threshold without positive examples")
    allowed_false_negatives = int(np.floor((1.0 - target) * len(positive_scores)))
    index = min(allowed_false_negatives, len(positive_scores) - 1)
    return float(positive_scores[index])


def binary_metrics(
    parents: pd.DataFrame,
    threshold: float,
) -> dict[str, Any]:
    labels = parents["cry_label"].to_numpy(dtype=np.int64)
    scores = parents["cry_score"].to_numpy(dtype=np.float64)
    predictions = (scores >= threshold).astype(np.int64)
    negatives = labels == 0
    false_positives = int(((predictions == 1) & negatives).sum())
    return {
        "threshold": threshold,
        "parents": len(parents),
        "positives": int((labels == 1).sum()),
        "negatives": int(negatives.sum()),
        "accuracy": float(accuracy_score(labels, predictions)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "false_positive_rate": float(false_positives / max(1, negatives.sum())),
        "false_positives": false_positives,
    }


def binary_operating_points(
    validation: pd.DataFrame,
    test: pd.DataFrame,
    targets: list[float],
) -> dict[str, Any]:
    validation_labels = validation["cry_label"].to_numpy(dtype=np.int64)
    validation_scores = validation["cry_score"].to_numpy(dtype=np.float64)
    result: dict[str, Any] = {}
    for target in targets:
        threshold = threshold_for_recall(validation_labels, validation_scores, target)
        result[f"{target:.2f}"] = {
            "validation": binary_metrics(validation, threshold),
            "test": binary_metrics(test, threshold),
        }
    return result


def binary_subgroup_metrics(
    parents: pd.DataFrame,
    threshold: float,
) -> dict[str, Any]:
    return {
        str(source): binary_metrics(group, threshold)
        for source, group in parents.groupby("source_tier")
    }


def type_metrics(parents: pd.DataFrame) -> dict[str, Any]:
    supervised = parents[parents["type_supervision_default"] == 1].copy()
    labels = supervised["type_index"].to_numpy(dtype=np.int64)
    score_columns = [f"type_score_{label}" for label in TYPE_LABELS]
    predictions = supervised[score_columns].to_numpy().argmax(axis=1)
    matrix = confusion_matrix(labels, predictions, labels=np.arange(5))
    per_class_recall = recall_score(
        labels, predictions, labels=np.arange(5), average=None, zero_division=0
    )
    majority_predictions = np.full(len(labels), 3, dtype=np.int64)
    return {
        "parents": len(supervised),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(labels, predictions, labels=np.arange(5), average="macro", zero_division=0)
        ),
        "per_class_recall": {
            label: float(value) for label, value in zip(TYPE_LABELS, per_class_recall)
        },
        "confusion_matrix": matrix.tolist(),
        "true_parent_counts": dict(Counter(supervised["type_label"])),
        "hungry_majority_baseline": {
            "accuracy": float(accuracy_score(labels, majority_predictions)),
            "macro_f1": float(
                f1_score(
                    labels,
                    majority_predictions,
                    labels=np.arange(5),
                    average="macro",
                    zero_division=0,
                )
            ),
        },
    }


def predict_parents(
    model: tf.keras.Model,
    frame: pd.DataFrame,
    values: np.ndarray,
    masks: np.ndarray,
    batch_size: int,
) -> pd.DataFrame:
    indices = frame["embedding_index"].to_numpy(dtype=np.int64)
    predictions = model.predict(
        {"embeddings": values[indices], "mask": masks[indices]},
        batch_size=batch_size,
        verbose=0,
    )
    for output_name, output in predictions.items():
        if not np.isfinite(output).all():
            raise ValueError(f"Model produced non-finite {output_name} predictions")
    return aggregate_predictions(frame, predictions["cry"], predictions["type"])


def train_fold(
    *,
    fold: int,
    manifest: pd.DataFrame,
    values: np.ndarray,
    masks: np.ndarray,
    config: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    fold_root = output_root / f"fold_{fold}"
    fold_root.mkdir(parents=True, exist_ok=True)
    is_cv = manifest["fixed_split"] == "cv"
    train_mask = (
        ((is_cv) & (manifest["cv_fold"] != fold))
        | (manifest["fixed_split"] == "aux_train")
        | (manifest["fixed_split"] == "binary_train")
    )
    validation_mask = (
        ((is_cv) & (manifest["cv_fold"] == fold))
        | (manifest["fixed_split"] == "binary_val")
    )
    test_mask = manifest["fixed_split"] == "binary_test"
    train_frame = manifest[train_mask].reset_index(drop=True)
    validation_frame = manifest[validation_mask].reset_index(drop=True)
    test_frame = manifest[test_mask].reset_index(drop=True)
    print(
        f"Fold {fold} split rows: train={len(train_frame)}, "
        f"validation={len(validation_frame)}, binary_test={len(test_frame)}",
        flush=True,
    )
    print(
        "Training rows by source: "
        + json.dumps(train_frame["source_dataset"].value_counts().to_dict(), sort_keys=True),
        flush=True,
    )
    supervised_types = train_frame[
        train_frame[config["data"]["type_supervision_column"]] == 1
    ]
    print(
        "Supervised training parents by cry type: "
        + json.dumps(
            supervised_types.groupby("type_label")["parent_id"].nunique().to_dict(),
            sort_keys=True,
        ),
        flush=True,
    )

    train_inputs, train_targets, train_weights = arrays_for_subset(
        train_frame, values, masks, config, training=True
    )
    validation_inputs, validation_targets, validation_weights = arrays_for_subset(
        validation_frame, values, masks, config, training=False
    )
    model = build_model(config, values.shape[1])
    model.summary(print_fn=lambda line: print(line, flush=True))
    probe_size = min(32, len(train_frame))
    probe = model.predict(
        {
            "embeddings": train_inputs["embeddings"][:probe_size],
            "mask": train_inputs["mask"][:probe_size],
        },
        verbose=0,
    )
    if not all(np.isfinite(output).all() for output in probe.values()):
        raise ValueError("Untrained model produced non-finite preflight predictions")
    print(
        "Finite-value preflight passed; starting model.fit().",
        flush=True,
    )
    callbacks = [
        tf.keras.callbacks.TerminateOnNaN(),
        tf.keras.callbacks.CSVLogger(fold_root / "training_log.csv"),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config["training"]["early_stopping_patience"],
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            patience=config["training"]["reduce_lr_patience"],
            factor=0.5,
            min_lr=1e-6,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            fold_root / "best.weights.h5",
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
        ),
    ]
    history = model.fit(
        train_inputs,
        train_targets,
        sample_weight=train_weights,
        validation_data=(validation_inputs, validation_targets, validation_weights),
        batch_size=config["training"]["batch_size"],
        epochs=config["training"]["epochs"],
        callbacks=callbacks,
        verbose=2,
    )
    if not np.isfinite(np.asarray(history.history["loss"], dtype=np.float64)).all():
        raise RuntimeError(
            "Training produced a non-finite loss. The fold was not marked complete."
        )
    print(
        f"Fold {fold} training completed with {len(history.history['loss'])} epochs; "
        f"best validation loss={float(np.min(history.history['val_loss'])):.6f}",
        flush=True,
    )
    model.save(fold_root / "model.keras")

    validation_parents = predict_parents(
        model,
        validation_frame,
        values,
        masks,
        config["training"]["batch_size"],
    )
    test_parents = predict_parents(
        model, test_frame, values, masks, config["training"]["batch_size"]
    )
    binary_validation = validation_parents[
        validation_parents["fixed_split"] == "binary_val"
    ]
    target_recall = config["evaluation"]["binary_target_recall"]
    threshold = threshold_for_recall(
        binary_validation["cry_label"].to_numpy(dtype=np.int64),
        binary_validation["cry_score"].to_numpy(dtype=np.float64),
        target_recall,
    )
    operating_points = binary_operating_points(
        binary_validation,
        test_parents,
        config["evaluation"]["binary_recall_operating_points"],
    )
    result = {
        "fold": fold,
        "train_rows": len(train_frame),
        "validation_rows": len(validation_frame),
        "test_rows": len(test_frame),
        "epochs_completed": len(history.history["loss"]),
        "validation_type": type_metrics(validation_parents),
        "validation_binary": binary_metrics(binary_validation, threshold),
        "test_binary": binary_metrics(test_parents, threshold),
        "binary_operating_points": operating_points,
        "test_binary_subgroups": binary_subgroup_metrics(test_parents, threshold),
    }
    print(
        f"Fold {fold} parent-level results: "
        f"type_macro_f1={result['validation_type']['macro_f1']:.4f}, "
        f"binary_test_recall={result['test_binary']['recall']:.4f}, "
        f"binary_test_fpr={result['test_binary']['false_positive_rate']:.4f}",
        flush=True,
    )
    validation_parents.to_csv(fold_root / "validation_parent_predictions.csv", index=False)
    test_parents.to_csv(fold_root / "binary_test_parent_predictions.csv", index=False)
    (fold_root / "metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    def values(path: tuple[str, ...]) -> list[float]:
        collected: list[float] = []
        for result in results:
            current: Any = result
            for key in path:
                current = current[key]
            collected.append(float(current))
        return collected

    summary: dict[str, Any] = {"folds": results}
    for name, path in {
        "type_macro_f1": ("validation_type", "macro_f1"),
        "type_accuracy": ("validation_type", "accuracy"),
        "binary_test_recall": ("test_binary", "recall"),
        "binary_test_false_positive_rate": ("test_binary", "false_positive_rate"),
    }.items():
        metric_values = values(path)
        summary[name] = {
            "mean": float(np.mean(metric_values)),
            "standard_deviation": float(np.std(metric_values)),
            "values": metric_values,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--overwrite-completed-folds",
        action="store_true",
        help="Retrain folds that already contain both metrics.json and model.keras.",
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    set_seeds(config["seed"])
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "resolved_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    values, masks, cached_ids = load_embedding_cache(args.cache_root)
    manifest = align_manifest(args.dataset_root, cached_ids)
    print(
        f"Loaded {len(manifest)} examples with embedding shape {values.shape}",
        flush=True,
    )
    results = []
    for fold in config["evaluation"]["folds"]:
        fold_root = args.output_root / f"fold_{int(fold)}"
        metrics_path = fold_root / "metrics.json"
        model_path = fold_root / "model.keras"
        if (
            not args.overwrite_completed_folds
            and metrics_path.is_file()
            and model_path.is_file()
        ):
            print(f"\nFold {fold} already complete; skipping", flush=True)
            results.append(json.loads(metrics_path.read_text(encoding="utf-8")))
            continue
        print(f"\nTraining fold {fold}", flush=True)
        set_seeds(config["seed"] + int(fold))
        results.append(
            train_fold(
                fold=int(fold),
                manifest=manifest,
                values=values,
                masks=masks,
                config=config,
                output_root=args.output_root,
            )
        )
        tf.keras.backend.clear_session()
    summary = summarize(results)
    (args.output_root / "cross_validation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
