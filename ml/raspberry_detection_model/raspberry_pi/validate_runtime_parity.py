#!/usr/bin/env python3
"""Compare the NumPy/ONNX Raspberry runtime with saved Colab predictions."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from run_cry_detector import (
    SOURCE_SAMPLE_RATE,
    THRESHOLDS,
    CryDetector,
    efficientat_spectrogram,
    linear_softmax,
    load_wav,
    temporal_instances,
)


def crop_with_padding(
    waveform: np.ndarray, start_sample: int, length: int
) -> np.ndarray:
    output = np.zeros(length, dtype=np.float32)
    source_start = max(start_sample, 0)
    source_end = min(start_sample + length, len(waveform))
    if source_end > source_start:
        destination_start = source_start - start_sample
        output[destination_start : destination_start + source_end - source_start] = (
            waveform[source_start:source_end]
        )
    return output


def bag_instances(dataset_root: Path, rows: list[dict[str, str]]) -> np.ndarray:
    annotation = rows[0]["annotation_type"]
    if annotation == "strong_window":
        row = rows[0]
        waveform = load_wav(dataset_root / row["audio_path"])
        centre = float(row["valid_start_s"]) + float(row["valid_duration_s"]) / 2.0
        length = 2 * SOURCE_SAMPLE_RATE
        start = round(centre * SOURCE_SAMPLE_RATE) - length // 2
        return crop_with_padding(waveform, start, length)[None, :]
    if annotation == "weak_bag":
        values = []
        for row in sorted(rows, key=lambda item: int(item["view_index"])):
            waveform = load_wav(dataset_root / row["audio_path"])
            instances, _ = temporal_instances(waveform)
            values.extend(instances)
        return np.stack(values)
    raise ValueError(f"Unsupported annotation type: {annotation}")


def main() -> None:
    model_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=model_root / "generated" / "raspberry_binary_v2",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=model_root / "artifacts" / "efficientat_mn10_binary_v2",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-4,
        help=(
            "Maximum cross-runtime score difference. The default permits "
            "minor floating-point frontend variation while decision parity "
            "is still required at every operating threshold."
        ),
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optionally save the JSON result to this path.",
    )
    args = parser.parse_args()

    manifest_path = args.dataset_root / "manifest.csv"
    prediction_path = args.artifact_root / "test_predictions.csv"
    model_path = args.artifact_root / "efficientat_mn10_cry_instance.onnx"
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    with prediction_path.open(newline="", encoding="utf-8") as handle:
        predictions = list(csv.DictReader(handle))

    rows_by_bag: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for row in manifest:
        if row["split"] == "test":
            rows_by_bag[row["bag_id"]].append(row)
    expected_by_bag = {row["bag_id"]: float(row["score"]) for row in predictions}
    if set(rows_by_bag) != set(expected_by_bag):
        raise RuntimeError("Test manifest bags do not match saved predictions")

    detector = CryDetector(
        model_path,
        threshold=THRESHOLDS["balanced"],
        threads=args.threads,
        verify_model=True,
    )
    silence = np.zeros(5 * SOURCE_SAMPLE_RATE, dtype=np.float32)
    self_test_silence_score = float(detector.score(silence)["score"])
    differences: list[float] = []
    decision_mismatches = {mode: 0 for mode in THRESHOLDS}
    largest: list[dict[str, Any]] = []
    bags = sorted(rows_by_bag)
    for index, bag_id in enumerate(bags, start=1):
        instances = bag_instances(args.dataset_root, rows_by_bag[bag_id])
        features = np.stack(
            [efficientat_spectrogram(instance) for instance in instances]
        )
        scores = detector.session.run(
            [detector.output_name], {detector.input_name: features}
        )[0].reshape(-1)
        actual = linear_softmax(scores)
        expected = expected_by_bag[bag_id]
        difference = abs(actual - expected)
        differences.append(difference)
        for mode, threshold in THRESHOLDS.items():
            if (actual >= threshold) != (expected >= threshold):
                decision_mismatches[mode] += 1
        largest.append(
            {
                "bag_id": bag_id,
                "expected": expected,
                "actual": actual,
                "absolute_error": difference,
            }
        )
        if index % 100 == 0 or index == len(bags):
            print(f"Validated bags: {index}/{len(bags)}", flush=True)

    largest.sort(key=lambda row: row["absolute_error"], reverse=True)
    result = {
        "valid": max(differences) <= args.tolerance,
        "bags": len(bags),
        "maximum_absolute_error": max(differences),
        "mean_absolute_error": float(np.mean(differences)),
        "decision_mismatches": decision_mismatches,
        "self_test_silence_score": self_test_silence_score,
        "tolerance": args.tolerance,
        "largest_differences": largest[:10],
    }
    result["valid"] = result["valid"] and not any(decision_mismatches.values())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(result, indent=2), flush=True)
    raise SystemExit(0 if result["valid"] else 1)


if __name__ == "__main__":
    main()
