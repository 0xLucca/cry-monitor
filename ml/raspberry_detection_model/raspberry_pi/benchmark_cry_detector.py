#!/usr/bin/env python3
"""Benchmark correctness and latency over a labeled WAV manifest."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from run_cry_detector import (
    DEFAULT_MODEL,
    SOURCE_SAMPLE_RATE,
    THRESHOLDS,
    CryDetector,
    load_wav,
)


def latency_summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "maximum": float(array.max()),
    }


def classification_summary(
    rows: list[dict[str, Any]],
) -> dict[str, float | int | None]:
    tp = sum(row["label"] == 1 and row["cry_detected"] for row in rows)
    fp = sum(row["label"] == 0 and row["cry_detected"] for row in rows)
    tn = sum(row["label"] == 0 and not row["cry_detected"] for row in rows)
    fn = sum(row["label"] == 1 and not row["cry_detected"] for row in rows)
    return {
        "samples": len(rows),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": (tp + tn) / len(rows),
        "recall": tp / (tp + fn) if tp + fn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
    }


def strong_window_instance(waveform: np.ndarray, record: dict[str, str]) -> np.ndarray:
    length = 2 * SOURCE_SAMPLE_RATE
    centre = float(record["valid_start_s"]) + float(record["valid_duration_s"]) / 2.0
    start = round(centre * SOURCE_SAMPLE_RATE) - length // 2
    output = np.zeros(length, dtype=np.float32)
    source_start = max(start, 0)
    source_end = min(start + length, len(waveform))
    if source_end > source_start:
        destination_start = source_start - start
        output[destination_start : destination_start + source_end - source_start] = (
            waveform[source_start:source_end]
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--audio-root",
        type=Path,
        help="Defaults to an audio directory beside the manifest.",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--sensitivity",
        choices=sorted(THRESHOLDS),
        default="balanced",
    )
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--respect-strong-annotations",
        action="store_true",
        help=(
            "Score only the centered two-second supervised region for "
            "strong_window rows; weak bags still use their full WAV."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("benchmark_results"),
    )
    args = parser.parse_args()

    audio_root = args.audio_root or args.manifest.parent / "audio"
    threshold = (
        args.threshold if args.threshold is not None else THRESHOLDS[args.sensitivity]
    )
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    if not records:
        raise ValueError("Benchmark manifest is empty")

    load_started = time.perf_counter()
    detector = CryDetector(
        args.model,
        threshold=threshold,
        threads=args.threads,
        verify_model=True,
    )
    model_load_ms = (time.perf_counter() - load_started) * 1000.0
    silence = np.zeros(5 * SOURCE_SAMPLE_RATE, dtype=np.float32)
    warmup = detector.score(silence)

    output: list[dict[str, Any]] = []
    benchmark_started = time.perf_counter()
    total_audio_seconds = 0.0
    for index, record in enumerate(records, start=1):
        waveform = load_wav(audio_root / record["file"])
        if (
            args.respect_strong_annotations
            and record["annotation_type"] == "strong_window"
        ):
            waveform = strong_window_instance(waveform, record)
        result = detector.score(waveform)
        total_audio_seconds += result["audio_duration_s"]
        output.append(
            {
                **record,
                "label": int(record["label"]),
                "cry_detected": bool(result["cry_detected"]),
                "score": float(result["score"]),
                "audio_duration_s": float(result["audio_duration_s"]),
                "frontend_ms": float(result["frontend_ms"]),
                "inference_ms": float(result["inference_ms"]),
                "total_ms": float(result["total_ms"]),
            }
        )
        if index % 10 == 0 or index == len(records):
            print(f"Benchmarked WAV files: {index}/{len(records)}", flush=True)
    benchmark_seconds = time.perf_counter() - benchmark_started

    by_source: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in output:
        by_source[row["source_name"]].append(row)
    summary = {
        "model": str(args.model.resolve()),
        "model_sha256": detector.model_sha256,
        "sensitivity": args.sensitivity,
        "threshold": threshold,
        "threads": args.threads,
        "respect_strong_annotations": args.respect_strong_annotations,
        "model_load_ms": model_load_ms,
        "warmup_total_ms": warmup["total_ms"],
        "classification": classification_summary(output),
        "classification_by_source": {
            source: classification_summary(rows)
            for source, rows in sorted(by_source.items())
        },
        "latency_ms": {
            "frontend": latency_summary([row["frontend_ms"] for row in output]),
            "onnx_inference": latency_summary([row["inference_ms"] for row in output]),
            "total": latency_summary([row["total_ms"] for row in output]),
        },
        "benchmark_wall_seconds": benchmark_seconds,
        "audio_seconds_processed": total_audio_seconds,
        "processing_realtime_factor": benchmark_seconds / total_audio_seconds,
        "audio_realtime_multiple": total_audio_seconds / benchmark_seconds,
    }

    args.output_root.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output_root / "predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
