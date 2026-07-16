#!/usr/bin/env python3
"""Compare Keras, float TFLite, and int8 TFLite window scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import yaml

from esp32_trigger.data import _build_log_mel_fn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("artifacts/fixed_v2_ds_cnn_1s_shuffled"),
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("../datasets/esp32_trigger_dataset_fixed_v2"),
    )
    parser.add_argument("--samples-per-source", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def select_examples(predictions: pd.DataFrame, samples_per_source: int, seed: int) -> pd.DataFrame:
    strong = predictions[predictions["annotation_type"].eq("strong_window")]
    parts = []
    for _, group in strong.groupby("source_name", sort=True):
        parts.append(group.sample(n=min(samples_per_source, len(group)), random_state=seed))
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def build_features(paths: list[str], config: dict, batch_size: int = 128) -> np.ndarray:
    to_log_mel = _build_log_mel_fn(config)

    def decode(path: tf.Tensor) -> tf.Tensor:
        audio_bytes = tf.io.read_file(path)
        audio, sample_rate = tf.audio.decode_wav(audio_bytes, desired_channels=1)
        tf.debugging.assert_equal(sample_rate, int(config["data"]["sample_rate_hz"]))
        audio = tf.squeeze(audio, axis=-1)
        tf.debugging.assert_equal(tf.shape(audio)[0], int(config["data"]["sample_rate_hz"]))
        return to_log_mel(audio)

    dataset = tf.data.Dataset.from_tensor_slices(paths)
    dataset = dataset.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size)
    return np.concatenate(list(dataset.as_numpy_iterator()), axis=0)


def run_tflite(model_path: Path, features: np.ndarray, batch_size: int = 128) -> tuple[np.ndarray, float]:
    outputs = []
    saturated = 0
    element_count = 0
    for start in range(0, len(features), batch_size):
        batch = features[start : start + batch_size]
        interpreter = tf.lite.Interpreter(model_path=str(model_path))
        input_detail = interpreter.get_input_details()[0]
        interpreter.resize_tensor_input(input_detail["index"], batch.shape, strict=False)
        interpreter.allocate_tensors()
        input_detail = interpreter.get_input_details()[0]
        output_detail = interpreter.get_output_details()[0]

        if input_detail["dtype"] == np.int8:
            scale, zero_point = input_detail["quantization"]
            model_input = np.clip(np.rint(batch / scale + zero_point), -128, 127).astype(np.int8)
            saturated += int(np.count_nonzero((model_input == -128) | (model_input == 127)))
            element_count += model_input.size
        else:
            model_input = batch.astype(input_detail["dtype"])

        interpreter.set_tensor(input_detail["index"], model_input)
        interpreter.invoke()
        output = interpreter.get_tensor(output_detail["index"]).reshape(-1)
        if output_detail["dtype"] == np.int8:
            scale, zero_point = output_detail["quantization"]
            output = (output.astype(np.float32) - zero_point) * scale
        outputs.append(output.astype(np.float32))
    saturation_rate = saturated / element_count if element_count else 0.0
    return np.concatenate(outputs), saturation_rate


def error_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    error = np.abs(reference - candidate)
    return {
        "mae": float(np.mean(error)),
        "p95_absolute_error": float(np.quantile(error, 0.95)),
        "max_absolute_error": float(np.max(error)),
        "pearson": float(np.corrcoef(reference, candidate)[0, 1]),
    }


def main() -> None:
    args = parse_args()
    artifact_dir = args.artifact_dir.resolve()
    dataset_root = args.dataset_root.resolve()
    config = yaml.safe_load((artifact_dir / "resolved_config.yaml").read_text())
    predictions = pd.read_csv(artifact_dir / "test_predictions.csv")
    examples = select_examples(predictions, args.samples_per_source, args.seed)
    examples["local_path"] = examples.apply(
        lambda row: str(dataset_root / row["split"] / row["label"] / Path(row["filepath"]).name),
        axis=1,
    )
    missing = [path for path in examples["local_path"] if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} selected dataset files; first: {missing[0]}")

    features = build_features(examples["local_path"].tolist(), config)
    keras_model = tf.keras.models.load_model(artifact_dir / "best_model.keras")
    keras_scores = keras_model.predict(features, batch_size=128, verbose=0).reshape(-1)
    float_scores, _ = run_tflite(artifact_dir / "cry_trigger_float32.tflite", features)
    int8_scores, saturation_rate = run_tflite(artifact_dir / "cry_trigger_int8.tflite", features)

    examples["keras_score"] = keras_scores
    examples["float_tflite_score"] = float_scores
    examples["int8_tflite_score"] = int8_scores
    comparisons = {
        "saved_colab_vs_keras": error_metrics(examples["score"].to_numpy(), keras_scores),
        "keras_vs_float_tflite": error_metrics(keras_scores, float_scores),
        "keras_vs_int8_tflite": error_metrics(keras_scores, int8_scores),
        "float_vs_int8_tflite": error_metrics(float_scores, int8_scores),
    }
    threshold_agreement = {}
    for threshold in (0.03, 0.10, 0.50):
        threshold_agreement[f"{threshold:.2f}"] = {
            "keras_vs_float": float(np.mean((keras_scores >= threshold) == (float_scores >= threshold))),
            "keras_vs_int8": float(np.mean((keras_scores >= threshold) == (int8_scores >= threshold))),
            "float_vs_int8": float(np.mean((float_scores >= threshold) == (int8_scores >= threshold))),
        }

    metrics = {
        "sample_count": len(examples),
        "samples_by_source": examples["source_name"].value_counts().sort_index().to_dict(),
        "int8_input_saturation_rate": saturation_rate,
        "comparisons": comparisons,
        "threshold_agreement": threshold_agreement,
    }
    (artifact_dir / "parity_metrics.json").write_text(json.dumps(metrics, indent=2))
    examples.to_csv(artifact_dir / "parity_predictions.csv", index=False)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
