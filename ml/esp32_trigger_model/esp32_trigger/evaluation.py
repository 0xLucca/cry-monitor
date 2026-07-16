"""Operating-point evaluation helpers for trained file-level models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


def collect_predictions(model, dataset, frame: pd.DataFrame) -> pd.DataFrame:
    label_parts = []
    score_parts = []
    for inputs, labels in dataset:
        scores = model(inputs, training=False).numpy().reshape(-1)
        label_parts.append(labels.numpy().astype(np.int32).reshape(-1))
        score_parts.append(scores)
    output = frame.copy().reset_index(drop=True)
    output["label_id"] = np.concatenate(label_parts)
    output["score"] = np.concatenate(score_parts)
    if len(output) != sum(len(part) for part in label_parts):
        raise AssertionError("Prediction count does not match manifest rows")
    return output


def metrics_at_threshold(frame: pd.DataFrame, threshold: float) -> dict:
    y_true = frame["label_id"].to_numpy(dtype=np.int32)
    y_pred = frame["score"].to_numpy() >= float(threshold)
    tp = int(np.sum((y_true == 1) & y_pred))
    tn = int(np.sum((y_true == 0) & ~y_pred))
    fp = int(np.sum((y_true == 0) & y_pred))
    fn = int(np.sum((y_true == 1) & ~y_pred))
    divide = lambda numerator, denominator: numerator / denominator if denominator else np.nan
    return {
        "threshold": float(threshold),
        "samples": len(frame),
        "positives": int(np.sum(y_true == 1)),
        "negatives": int(np.sum(y_true == 0)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "recall": divide(tp, tp + fn),
        "precision": divide(tp, tp + fp),
        "false_positive_rate": divide(fp, fp + tn),
        "specificity": divide(tn, tn + fp),
        "accuracy": divide(tp + tn, len(frame)),
    }


def threshold_for_recall(frame: pd.DataFrame, target_recall: float) -> float:
    _, recall, thresholds = precision_recall_curve(frame["label_id"], frame["score"])
    eligible = np.flatnonzero(recall[:-1] >= target_recall)
    if not len(eligible):
        raise ValueError(f"No threshold reaches recall {target_recall:.3f}")
    index = eligible[np.argmax(thresholds[eligible])]
    return float(thresholds[index])


def run_operating_point_evaluation(
    results: dict,
    output_dir: str | Path,
    target_recalls: tuple[float, ...] = (0.90, 0.95, 0.98),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_dir = Path(output_dir)
    val_predictions = collect_predictions(
        results["file_model"], results["datasets"]["val_ds"], results["datasets"]["val_df"]
    )
    test_predictions = collect_predictions(
        results["file_model"], results["datasets"]["test_ds"], results["datasets"]["test_df"]
    )
    rows = []
    for target_recall in target_recalls:
        threshold = threshold_for_recall(val_predictions, target_recall)
        val_metrics = metrics_at_threshold(val_predictions, threshold)
        test_metrics = metrics_at_threshold(test_predictions, threshold)
        rows.append(
            {
                "target_validation_recall": target_recall,
                **{f"val_{key}": value for key, value in val_metrics.items()},
                **{f"test_{key}": value for key, value in test_metrics.items()},
            }
        )
    operating_points = pd.DataFrame(rows)
    chosen_target = 0.95 if 0.95 in target_recalls else target_recalls[0]
    chosen_threshold = float(
        operating_points.loc[
            operating_points["target_validation_recall"].eq(chosen_target), "val_threshold"
        ].iloc[0]
    )
    subgroup_rows = []
    for column in ("source_name", "domain", "annotation_type"):
        for value, group in test_predictions.groupby(column, dropna=False):
            subgroup_rows.append(
                {"grouping": column, "group": str(value), **metrics_at_threshold(group, chosen_threshold)}
            )
    subgroup_metrics = pd.DataFrame(subgroup_rows)
    val_predictions.to_csv(output_dir / "validation_predictions.csv", index=False)
    test_predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    operating_points.to_csv(output_dir / "operating_points.csv", index=False)
    subgroup_metrics.to_csv(output_dir / "subgroup_metrics_at_95_recall.csv", index=False)
    (output_dir / "selected_threshold.json").write_text(
        json.dumps(
            {
                "selection_split": "val",
                "target_recall": chosen_target,
                "threshold": chosen_threshold,
            },
            indent=2,
        )
    )
    return operating_points, subgroup_metrics
