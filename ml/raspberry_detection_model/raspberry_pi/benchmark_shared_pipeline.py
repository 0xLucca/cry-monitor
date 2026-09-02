#!/usr/bin/env python3
"""Compare full EfficientAT models with the shared-prefix Raspberry pipeline."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from run_cry_detector import (
    DEFAULT_BINARY_TAIL,
    DEFAULT_MODEL,
    DEFAULT_SHARED_PREFIX,
    THRESHOLDS,
    CryDetector,
    PreparedEfficientATInput,
    SharedEfficientATEncoder,
    load_wav,
)

CLASSIFIER_RUNTIME = (
    Path(__file__).resolve().parents[2]
    / "raspberry_classification_model"
    / "raspberry_pi"
)
if str(CLASSIFIER_RUNTIME) not in sys.path:
    sys.path.insert(0, str(CLASSIFIER_RUNTIME))

from run_cry_type_classifier import (  # noqa: E402
    DEFAULT_LABEL_MAP,
    DEFAULT_TYPE_TAIL,
    LABELS,
    CryTypeClassifier,
)
from run_cry_type_classifier import (
    DEFAULT_MODEL as DEFAULT_TYPE_MODEL,
)


def elapsed_ms(function: Callable[[], Any]) -> float:
    started = time.perf_counter()
    function()
    return (time.perf_counter() - started) * 1000.0


def summary(reference: list[float], candidate: list[float]) -> dict[str, float]:
    reference_median = statistics.median(reference)
    candidate_median = statistics.median(candidate)
    reference_mean = statistics.mean(reference)
    candidate_mean = statistics.mean(candidate)
    return {
        "reference_median_ms": reference_median,
        "shared_median_ms": candidate_median,
        "median_reduction_percent": 100.0 * (1.0 - candidate_median / reference_median),
        "reference_mean_ms": reference_mean,
        "shared_mean_ms": candidate_mean,
        "mean_reduction_percent": 100.0 * (1.0 - candidate_mean / reference_mean),
    }


def discover_wavs(inputs: list[Path], maximum_per_input: int | None) -> list[Path]:
    paths: list[Path] = []
    for value in inputs:
        if value.is_dir():
            discovered = sorted(value.rglob("*.wav"))
            paths.extend(
                discovered
                if maximum_per_input is None
                else discovered[:maximum_per_input]
            )
        elif value.is_file():
            paths.append(value)
        else:
            raise FileNotFoundError(value)
    return list(dict.fromkeys(path.resolve() for path in paths))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--maximum-files-per-input", type=int)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--sensitivity", choices=sorted(THRESHOLDS), default="balanced")
    parser.add_argument("--full-detector", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--full-type-model", type=Path, default=DEFAULT_TYPE_MODEL)
    parser.add_argument("--shared-prefix", type=Path, default=DEFAULT_SHARED_PREFIX)
    parser.add_argument("--binary-tail", type=Path, default=DEFAULT_BINARY_TAIL)
    parser.add_argument("--type-tail", type=Path, default=DEFAULT_TYPE_TAIL)
    parser.add_argument("--label-map", type=Path, default=DEFAULT_LABEL_MAP)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.repeats <= 0:
        raise SystemExit("--repeats must be positive")
    paths = discover_wavs(args.inputs, args.maximum_files_per_input)
    if not paths:
        raise SystemExit("No WAV files found")

    threshold = THRESHOLDS[args.sensitivity]
    full_detector = CryDetector(
        args.full_detector.resolve(),
        threshold=threshold,
        threads=args.threads,
        verify_model=True,
    )
    full_classifier = CryTypeClassifier(
        args.full_type_model.resolve(),
        args.label_map.resolve(),
        threads=args.threads,
        verify_model=True,
    )
    shared_encoder = SharedEfficientATEncoder(
        args.shared_prefix.resolve(),
        threads=args.threads,
        verify_model=True,
    )
    tail_detector = CryDetector(
        args.binary_tail.resolve(),
        threshold=threshold,
        threads=args.threads,
        verify_model=True,
    )
    tail_classifier = CryTypeClassifier(
        args.type_tail.resolve(),
        args.label_map.resolve(),
        threads=args.threads,
        verify_model=True,
    )

    waveforms = [load_wav(path) for path in paths]
    prepared = [full_detector.prepare(waveform) for waveform in waveforms]
    warm = prepared[0]
    full_detector.score_prepared(warm)
    full_classifier.classify_prepared(warm)
    warm_encoded = shared_encoder.encode(warm)
    tail_detector.score_encoded(warm_encoded)
    tail_classifier.classify_encoded(warm_encoded)

    maximum_detector_error = 0.0
    maximum_type_error = 0.0
    detector_mismatches = 0
    type_candidate_mismatches = 0
    type_acceptance_mismatches = 0
    positive_clips = 0
    for values in prepared:
        reference_detector = full_detector.score_prepared(values)
        reference_type = full_classifier.classify_prepared(values)
        encoded = shared_encoder.encode(values)
        candidate_detector = tail_detector.score_encoded(encoded)
        candidate_type = tail_classifier.classify_encoded(encoded)
        maximum_detector_error = max(
            maximum_detector_error,
            abs(reference_detector["score"] - candidate_detector["score"]),
        )
        maximum_type_error = max(
            maximum_type_error,
            max(
                abs(
                    reference_type["probabilities"][label]
                    - candidate_type["probabilities"][label]
                )
                for label in LABELS
            ),
        )
        detector_mismatches += (
            reference_detector["cry_detected"] != candidate_detector["cry_detected"]
        )
        type_candidate_mismatches += (
            reference_type["candidate_label"] != candidate_type["candidate_label"]
        )
        type_acceptance_mismatches += (
            reference_type["accepted"] != candidate_type["accepted"]
        )
        positive_clips += int(reference_detector["cry_detected"])

    timings: dict[str, dict[str, list[float]]] = {
        "detection_only_model_compute": {"reference": [], "shared": []},
        "detection_plus_type_model_compute": {"reference": [], "shared": []},
        "gated_end_to_end": {"reference": [], "shared": []},
    }

    def full_detection(values: PreparedEfficientATInput) -> None:
        full_detector.score_prepared(values)

    def shared_detection(values: PreparedEfficientATInput) -> None:
        tail_detector.score_encoded(shared_encoder.encode(values))

    def full_dual(values: PreparedEfficientATInput) -> None:
        full_detector.score_prepared(values)
        full_classifier.classify_prepared(values)

    def shared_dual(values: PreparedEfficientATInput) -> None:
        encoded = shared_encoder.encode(values)
        tail_detector.score_encoded(encoded)
        tail_classifier.classify_encoded(encoded)

    def full_gated(waveform: np.ndarray) -> None:
        values = full_detector.prepare(waveform)
        result = full_detector.score_prepared(values)
        if result["cry_detected"]:
            full_classifier.classify_prepared(values)

    def shared_gated(waveform: np.ndarray) -> None:
        values = tail_detector.prepare(waveform)
        encoded = shared_encoder.encode(values)
        result = tail_detector.score_encoded(encoded)
        if result["cry_detected"]:
            tail_classifier.classify_encoded(encoded)

    for file_index, (waveform, values) in enumerate(
        zip(waveforms, prepared, strict=True)
    ):
        scenarios = (
            (
                "detection_only_model_compute",
                lambda values=values: full_detection(values),
                lambda values=values: shared_detection(values),
            ),
            (
                "detection_plus_type_model_compute",
                lambda values=values: full_dual(values),
                lambda values=values: shared_dual(values),
            ),
            (
                "gated_end_to_end",
                lambda waveform=waveform: full_gated(waveform),
                lambda waveform=waveform: shared_gated(waveform),
            ),
        )
        for repeat in range(args.repeats):
            for name, reference_call, shared_call in scenarios:
                if (file_index + repeat) % 2:
                    timings[name]["shared"].append(elapsed_ms(shared_call))
                    timings[name]["reference"].append(elapsed_ms(reference_call))
                else:
                    timings[name]["reference"].append(elapsed_ms(reference_call))
                    timings[name]["shared"].append(elapsed_ms(shared_call))

    report = {
        "files": len(paths),
        "repeats_per_file": args.repeats,
        "threads": args.threads,
        "sensitivity": args.sensitivity,
        "positive_clips": positive_clips,
        "parity": {
            "maximum_detector_score_error": maximum_detector_error,
            "maximum_type_probability_error": maximum_type_error,
            "detector_decision_mismatches": detector_mismatches,
            "type_candidate_mismatches": type_candidate_mismatches,
            "type_acceptance_mismatches": type_acceptance_mismatches,
        },
        "timings": {
            name: summary(values["reference"], values["shared"])
            for name, values in timings.items()
        },
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
