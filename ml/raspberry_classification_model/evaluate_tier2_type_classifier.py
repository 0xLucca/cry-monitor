#!/usr/bin/env python3
"""Evaluate the Tier-1 V2 EfficientAT classifier on InfantCry-DBL Tier 2."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


CODE_ROOT = Path(__file__).resolve().parent
DETECTION_RUNTIME = CODE_ROOT.parent / "raspberry_detection_model" / "raspberry_pi"
CLASSIFICATION_RUNTIME = CODE_ROOT / "raspberry_pi"
sys.path.insert(0, str(DETECTION_RUNTIME))
sys.path.insert(0, str(CLASSIFICATION_RUNTIME))

from run_cry_type_classifier import LABELS, CryTypeClassifier, sha256  # noqa: E402


SOURCE_LABELS = {
    "eairh": "belly_pain",
    "eh": "burping",
    "heh": "discomfort",
    "neh": "hungry",
    "owh": "tired",
}
SAMPLE_RATE = 16_000


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def locate_dataset_root(path: Path) -> Path:
    if (path / "metadata.csv").is_file():
        return path
    candidates = list(path.rglob("metadata.csv"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected exactly one metadata.csv under {path}, found {len(candidates)}"
        )
    return candidates[0].parent


def load_for_live_runtime(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    waveform, rate = sf.read(path, dtype="float32", always_2d=True)
    channels = int(waveform.shape[1])
    mono = waveform.mean(axis=1, dtype=np.float32)
    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    if rate != SAMPLE_RATE:
        divisor = math.gcd(rate, SAMPLE_RATE)
        mono = resample_poly(
            mono,
            SAMPLE_RATE // divisor,
            rate // divisor,
        ).astype(np.float32, copy=False)
    return mono, {
        "source_sample_rate_hz": int(rate),
        "source_channels": channels,
        "source_duration_s": float(len(waveform) / rate),
    }


def tier1_hash_metadata(
    split_assignments: Path,
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    splits: defaultdict[str, set[str]] = defaultdict(set)
    labels: defaultdict[str, set[str]] = defaultdict(set)
    with split_assignments.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            digest = row["original_sha256"]
            splits[digest].add(row["split"])
            labels[digest].add(row["label"])
    return dict(splits), dict(labels)


def metric_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    y_true = [row["true_label"] for row in rows]
    y_pred = [row["candidate_label"] for row in rows]
    accepted = [row for row in rows if row["accepted"]]
    accepted_true = [row["true_label"] for row in accepted]
    accepted_pred = [row["candidate_label"] for row in accepted]
    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )
    majority_count = max(Counter(y_true).values())
    result: dict[str, Any] = {
        "files": len(rows),
        "unique_audio_hashes": len({row["sha256"] for row in rows}),
        "true_class_counts": dict(sorted(Counter(y_true).items())),
        "candidate_prediction_counts": dict(sorted(Counter(y_pred).items())),
        "candidate_accuracy": float(accuracy_score(y_true, y_pred)),
        "candidate_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "candidate_macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro")),
        "candidate_weighted_f1": float(
            f1_score(y_true, y_pred, labels=LABELS, average="weighted")
        ),
        "confusion_matrix_rows_true_columns_predicted": confusion_matrix(
            y_true, y_pred, labels=LABELS
        ).tolist(),
        "per_class": {
            label: {
                key: float(report[label][key])
                for key in ("precision", "recall", "f1-score", "support")
            }
            for label in LABELS
        },
        "mean_confidence": float(np.mean([row["confidence"] for row in rows])),
        "majority_class_baseline_accuracy": float(majority_count / len(rows)),
        "selective": {
            "accepted_files": len(accepted),
            "abstained_files": len(rows) - len(accepted),
            "coverage": float(len(accepted) / len(rows)),
            "accepted_accuracy": (
                float(accuracy_score(accepted_true, accepted_pred)) if accepted else None
            ),
            "accepted_balanced_accuracy": (
                float(balanced_accuracy_score(accepted_true, accepted_pred))
                if accepted
                else None
            ),
            "accepted_macro_f1": (
                float(
                    f1_score(
                        accepted_true,
                        accepted_pred,
                        labels=LABELS,
                        average="macro",
                    )
                )
                if accepted
                else None
            ),
            "abstentions_by_true_class": dict(
                sorted(Counter(row["true_label"] for row in rows if not row["accepted"]).items())
            ),
        },
    }
    return result


def write_predictions(path: Path, rows: list[dict[str, Any]]) -> None:
    probability_fields = [f"probability_{label}" for label in LABELS]
    fields = [
        "relative_path",
        "source_label",
        "true_label",
        "sha256",
        "duplicate_count_in_tier2",
        "overlaps_tier1",
        "tier1_splits",
        "tier1_labels",
        "tier1_label_agrees",
        "source_sample_rate_hz",
        "source_channels",
        "source_duration_s",
        "instances",
        "candidate_label",
        "accepted",
        "reported_label",
        "confidence",
        *probability_fields,
        "frontend_ms",
        "inference_ms",
        "total_ms",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flat = {key: row[key] for key in fields if not key.startswith("probability_")}
            for label in LABELS:
                flat[f"probability_{label}"] = row["probabilities"][label]
            writer.writerow(flat)


def parse_args() -> argparse.Namespace:
    datasets = CODE_ROOT.parent / "datasets"
    artifact = CODE_ROOT / "artifacts" / "efficientat_mn10_type_tier1_v2"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dbl-root",
        type=Path,
        default=datasets / "infantcry-dbl-v1",
    )
    parser.add_argument("--artifact-root", type=Path, default=artifact)
    parser.add_argument(
        "--split-assignments",
        type=Path,
        default=CODE_ROOT
        / "generated"
        / "cry_type_tier1_paired_v2"
        / "split_assignments.csv",
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_root = locate_dataset_root(args.dbl_root.resolve())
    tier2_root = dataset_root / "1214 Collected Data"
    files = sorted(tier2_root.rglob("*.wav"))
    if len(files) != 1214:
        raise RuntimeError(f"Expected 1,214 Tier 2 WAV files, found {len(files)}")

    model_path = args.artifact_root / "efficientat_mn10_cry_type_tier1_v2_instance.onnx"
    label_map_path = args.artifact_root / "label_map.json"
    evaluation_path = args.artifact_root / "evaluation.json"
    artifact_evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    expected_hash = artifact_evaluation["onnx"]["sha256"]
    actual_hash = sha256(model_path)
    if actual_hash != expected_hash:
        raise RuntimeError(
            f"Artifact ONNX hash mismatch: expected {expected_hash}, received {actual_hash}"
        )

    tier1_splits, tier1_labels = tier1_hash_metadata(args.split_assignments)
    digests = {path: file_sha256(path) for path in files}
    tier2_duplicate_counts = Counter(digests.values())
    classifier = CryTypeClassifier(
        model_path,
        label_map_path,
        threads=args.threads,
        verify_model=False,
    )

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, path in enumerate(files, start=1):
        source_label = path.parent.name
        if source_label not in SOURCE_LABELS:
            raise ValueError(f"Unexpected Tier 2 class directory: {source_label}")
        digest = digests[path]
        waveform, source = load_for_live_runtime(path)
        result = classifier.classify(waveform)
        overlap_splits = sorted(tier1_splits.get(digest, set()))
        overlap_labels = sorted(tier1_labels.get(digest, set()))
        true_label = SOURCE_LABELS[source_label]
        rows.append(
            {
                "relative_path": path.relative_to(dataset_root).as_posix(),
                "source_label": source_label,
                "true_label": true_label,
                "sha256": digest,
                "duplicate_count_in_tier2": tier2_duplicate_counts[digest],
                "overlaps_tier1": bool(overlap_splits),
                "tier1_splits": ";".join(overlap_splits),
                "tier1_labels": ";".join(overlap_labels),
                "tier1_label_agrees": (
                    None if not overlap_labels else set(overlap_labels) == {true_label}
                ),
                **source,
                "instances": len(result["instance_predictions"]),
                "candidate_label": result["candidate_label"],
                "accepted": result["accepted"],
                "reported_label": result["label"],
                "confidence": result["confidence"],
                "probabilities": result["probabilities"],
                "frontend_ms": result["frontend_ms"],
                "inference_ms": result["inference_ms"],
                "total_ms": result["total_ms"],
            }
        )
        if index % 50 == 0 or index == len(files):
            elapsed = time.perf_counter() - started
            print(
                f"Evaluated {index}/{len(files)} files in {elapsed:.1f}s "
                f"({index / elapsed:.1f} files/s)",
                flush=True,
            )

    no_train_overlap = [row for row in rows if "train" not in row["tier1_splits"].split(";")]
    no_tier1_overlap = [row for row in rows if not row["overlaps_tier1"]]
    seen: set[str] = set()
    unique_no_tier1_overlap: list[dict[str, Any]] = []
    for row in no_tier1_overlap:
        if row["sha256"] not in seen:
            seen.add(row["sha256"])
            unique_no_tier1_overlap.append(row)

    output_root = (
        args.output_root.resolve()
        if args.output_root
        else args.artifact_root.resolve() / "tier2_evaluation"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    predictions_path = output_root / "tier2_predictions.csv"
    metrics_path = output_root / "tier2_metrics.json"
    write_predictions(predictions_path, rows)

    overlap_rows = [row for row in rows if row["overlaps_tier1"]]
    metrics = {
        "evaluation_scope": "InfantCry-DBL Tier 2 cry-type labels",
        "model": {
            "path": str(model_path.resolve()),
            "sha256": actual_hash,
            "labels": LABELS,
            "temperature": classifier.temperature,
            "abstention_threshold": classifier.abstention_threshold,
        },
        "runtime": {
            "preprocessing": (
                "soundfile float32 decode, channel mean, scipy polyphase resampling "
                "to 16 kHz when required, deployed temporal instances/frontend/ONNX/"
                "log-mean-exp pooling/calibration/abstention"
            ),
            "source_format_counts": {
                f"{rate_hz}Hz_{channels}ch": count
                for (rate_hz, channels), count in sorted(
                    Counter(
                        (row["source_sample_rate_hz"], row["source_channels"])
                        for row in rows
                    ).items()
                )
            },
            "elapsed_s": time.perf_counter() - started,
            "mean_total_ms_per_file": float(np.mean([row["total_ms"] for row in rows])),
        },
        "overlap_audit": {
            "tier2_files": len(rows),
            "tier2_unique_hashes": len({row["sha256"] for row in rows}),
            "tier2_files_overlapping_any_tier1": len(overlap_rows),
            "tier2_unique_hashes_overlapping_any_tier1": len(
                {row["sha256"] for row in overlap_rows}
            ),
            "overlapping_files_by_tier1_split": dict(
                sorted(
                    Counter(
                        split
                        for row in overlap_rows
                        for split in row["tier1_splits"].split(";")
                        if split
                    ).items()
                )
            ),
            "overlapping_files_with_label_conflict": sum(
                row["tier1_label_agrees"] is False for row in overlap_rows
            ),
        },
        "metrics": {
            "all_tier2_files": metric_block(rows),
            "exclude_exact_tier1_train_overlaps": metric_block(no_train_overlap),
            "exclude_exact_any_tier1_overlaps": metric_block(no_tier1_overlap),
            "unique_audio_exclude_exact_any_tier1_overlaps": metric_block(
                unique_no_tier1_overlap
            ),
        },
        "interpretation_notes": [
            "Candidate metrics score the argmax class for every file.",
            "Selective metrics score only files above the artifact's validation-selected threshold.",
            "The strict independent view removes every exact Tier 1 overlap and keeps one row per Tier 2 audio hash.",
            "Tier 2 labels are treated as benchmark targets, not verified real-world causes of crying.",
        ],
        "outputs": {
            "predictions_csv": str(predictions_path),
            "metrics_json": str(metrics_path),
        },
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(metrics["metrics"], indent=2, sort_keys=True))
    print(f"Wrote {predictions_path}")
    print(f"Wrote {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
