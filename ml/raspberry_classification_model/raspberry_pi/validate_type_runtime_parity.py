#!/usr/bin/env python3
"""Compare Raspberry ONNX predictions with the saved Colab test predictions."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from run_cry_type_classifier import (
    DEFAULT_LABEL_MAP,
    DEFAULT_MODEL,
    LABELS,
    MAX_INSTANCES,
    CryTypeClassifier,
    softmax,
)

SAMPLE_RATE = 16_000
INSTANCE_SAMPLES = 32_000
HOP_SAMPLES = 16_000


def crop_with_padding(waveform: np.ndarray, start: int) -> np.ndarray:
    result = np.zeros(INSTANCE_SAMPLES, dtype=np.float32)
    source_start = max(0, start)
    source_end = min(len(waveform), start + INSTANCE_SAMPLES)
    if source_end > source_start:
        destination = source_start - start
        result[destination : destination + source_end - source_start] = waveform[
            source_start:source_end
        ]
    return result


def bag_instances(
    dataset_root: Path,
    rows: list[dict[str, str]],
) -> tuple[np.ndarray, list[float], float]:
    instances: list[np.ndarray] = []
    starts_seconds: list[float] = []
    total_duration = 0.0
    for row in sorted(rows, key=lambda value: int(value["view_index"])):
        waveform, rate = sf.read(
            dataset_root / row["audio_path"],
            dtype="float32",
            always_2d=False,
        )
        if rate != SAMPLE_RATE or waveform.ndim != 1:
            raise ValueError(f"Invalid prepared audio: {row['audio_path']}")
        valid = max(1, round(float(row["valid_duration_s"]) * SAMPLE_RATE))
        padding = max(0, (len(waveform) - valid) // 2)
        last = max(padding, padding + valid - INSTANCE_SAMPLES)
        starts = list(range(padding, last + 1, HOP_SAMPLES))
        if not starts or starts[-1] != last:
            starts.append(last)
        instances.extend(crop_with_padding(waveform, start) for start in starts)
        starts_seconds.extend((total_duration + start - padding) / SAMPLE_RATE for start in starts)
        total_duration += valid / SAMPLE_RATE
    if len(instances) > MAX_INSTANCES:
        indices = np.linspace(0, len(instances) - 1, MAX_INSTANCES).round().astype(int)
        instances = [instances[int(index)] for index in indices]
        starts_seconds = [starts_seconds[int(index)] for index in indices]
    return np.stack(instances), starts_seconds, total_duration


def load_rows(path: Path) -> dict[str, list[dict[str, str]]]:
    grouped: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "test":
                grouped[row["bag_id"]].append(row)
    return dict(grouped)


def load_expected(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["bag_id"]: row for row in csv.DictReader(handle)}


def selected_bags(
    expected: dict[str, dict[str, str]],
    limit_per_class: int,
) -> list[str]:
    if limit_per_class <= 0:
        return sorted(expected)
    counts: Counter[str] = Counter()
    selected: list[str] = []
    for bag_id, row in sorted(expected.items()):
        label = row["label_name"]
        if counts[label] < limit_per_class:
            selected.append(bag_id)
            counts[label] += 1
    missing = {label: limit_per_class - counts[label] for label in LABELS if counts[label] < limit_per_class}
    if missing:
        raise ValueError(f"Not enough test bags for balanced sample: {missing}")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--label-map", type=Path, default=DEFAULT_LABEL_MAP)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit-per-class", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-unverified-model", action="store_true")
    args = parser.parse_args()

    rows = load_rows(args.dataset_root / "manifest.csv")
    expected = load_expected(args.predictions)
    bags = selected_bags(expected, args.limit_per_class)
    classifier = CryTypeClassifier(
        args.model.resolve(),
        args.label_map.resolve(),
        threads=args.threads,
        verify_model=not args.allow_unverified_model,
    )

    maximum_probability_error = 0.0
    candidate_mismatches = 0
    acceptance_mismatches = 0
    latencies: list[float] = []
    records: list[dict[str, Any]] = []
    for index, bag_id in enumerate(bags, start=1):
        instances, starts, duration = bag_instances(args.dataset_root, rows[bag_id])
        actual = classifier.classify_instances(
            instances,
            starts,
            audio_duration_s=duration,
        )
        saved = expected[bag_id]
        saved_logits = np.array(
            [float(saved[f"logit_{label}"]) for label in LABELS],
            dtype=np.float64,
        )
        saved_probabilities = softmax(saved_logits / classifier.temperature)
        actual_probabilities = np.array(
            [actual["probabilities"][label] for label in LABELS],
            dtype=np.float64,
        )
        error = float(np.max(np.abs(saved_probabilities - actual_probabilities)))
        expected_index = int(saved_probabilities.argmax())
        expected_accepted = (
            float(saved_probabilities[expected_index]) >= classifier.abstention_threshold
        )
        candidate_match = actual["candidate_label"] == LABELS[expected_index]
        accepted_match = actual["accepted"] == expected_accepted
        maximum_probability_error = max(maximum_probability_error, error)
        candidate_mismatches += int(not candidate_match)
        acceptance_mismatches += int(not accepted_match)
        latencies.append(float(actual["total_ms"]))
        records.append(
            {
                "bag_id": bag_id,
                "label": saved["label_name"],
                "instances": len(instances),
                "maximum_probability_error": error,
                "candidate_match": candidate_match,
                "acceptance_match": accepted_match,
                "latency_ms": actual["total_ms"],
            }
        )
        if index % 25 == 0 or index == len(bags):
            print(f"Validated {index}/{len(bags)} bags", flush=True)

    summary = {
        "bags": len(bags),
        "maximum_probability_error": maximum_probability_error,
        "candidate_mismatches": candidate_mismatches,
        "acceptance_mismatches": acceptance_mismatches,
        "latency_ms": {
            "mean": float(np.mean(latencies)),
            "median": float(np.median(latencies)),
            "p95": float(np.percentile(latencies, 95)),
            "maximum": float(np.max(latencies)),
        },
        "passed": (
            maximum_probability_error <= 1e-4
            and candidate_mismatches == 0
            and acceptance_mismatches == 0
        ),
        "records": records,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, indent=2, sort_keys=True))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
