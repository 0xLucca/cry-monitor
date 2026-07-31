#!/usr/bin/env python3
"""Audit the local Donate-a-Cry corpus without third-party dependencies.

The report is deliberately based on recording files and app-instance UUIDs, not
on augmented windows. This keeps the unit of evidence visible when evaluating a
small, highly imbalanced corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


CLASS_TO_REASON = {
    "belly_pain": {"bp"},
    "burping": {"bu"},
    # The cleaned corpus intentionally merged cold/hot into discomfort.
    "discomfort": {"dc", "ch"},
    "hungry": {"hu"},
    "tired": {"ti"},
}


def parse_filename(path: Path) -> dict[str, str]:
    """Parse stable fields from the Donate-a-Cry filename convention."""

    stem = path.stem.removesuffix("_rerecorded")
    parts = stem.rsplit("-", 5)
    if len(parts) != 6:
        raise ValueError(f"Unexpected Donate-a-Cry filename: {path.name}")
    prefix, timestamp, app_version, gender, age, reason = parts
    # The app instance identifier is the first 36 characters. Splitting on '-'
    # cannot recover it because a UUID itself contains hyphens.
    app_instance_uuid = prefix[:36]
    return {
        "app_instance_uuid": app_instance_uuid.lower(),
        "timestamp": timestamp,
        "app_version": app_version,
        "gender": gender,
        "age": age,
        "reason": reason,
    }


def wav_metadata(path: Path) -> dict[str, int | float]:
    with wave.open(str(path), "rb") as wav_file:
        frames = wav_file.getnframes()
        sample_rate = wav_file.getframerate()
        return {
            "sample_rate_hz": sample_rate,
            "channels": wav_file.getnchannels(),
            "sample_width_bytes": wav_file.getsampwidth(),
            "frames": frames,
            "duration_s": frames / sample_rate,
        }


def rounded(value: float) -> float:
    return round(value, 6)


def audit(
    original_root: Path,
    rerecorded_root: Path | None = None,
    comparison_root: Path | None = None,
) -> dict[str, Any]:
    files = sorted(original_root.rglob("*.wav"))
    if not files:
        raise FileNotFoundError(f"No WAV files found under {original_root}")

    records: list[dict[str, Any]] = []
    hashes: defaultdict[str, list[str]] = defaultdict(list)
    mismatches: list[str] = []

    for path in files:
        fields = parse_filename(path)
        audio = wav_metadata(path)
        class_name = path.parent.name
        expected_reasons = CLASS_TO_REASON.get(class_name, set())
        if fields["reason"] not in expected_reasons:
            mismatches.append(path.relative_to(original_root).as_posix())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes[digest].append(path.relative_to(original_root).as_posix())
        records.append({"class_name": class_name, **fields, **audio})

    by_class: dict[str, dict[str, Any]] = {}
    for class_name in sorted({record["class_name"] for record in records}):
        class_records = [record for record in records if record["class_name"] == class_name]
        durations = [float(record["duration_s"]) for record in class_records]
        by_class[class_name] = {
            "files": len(class_records),
            "share_percent": rounded(100 * len(class_records) / len(records)),
            "app_instance_uuids": len(
                {record["app_instance_uuid"] for record in class_records}
            ),
            "duration_s": rounded(sum(durations)),
            "median_duration_s": rounded(statistics.median(durations)),
        }

    format_counts = Counter(
        (
            int(record["sample_rate_hz"]),
            int(record["channels"]),
            int(record["sample_width_bytes"]),
        )
        for record in records
    )
    duplicate_groups = [paths for paths in hashes.values() if len(paths) > 1]
    classes_by_group: defaultdict[str, set[str]] = defaultdict(set)
    for record in records:
        classes_by_group[str(record["app_instance_uuid"])].add(str(record["class_name"]))

    rerecorded: dict[str, Any] | None = None
    if rerecorded_root is not None and rerecorded_root.exists():
        rerecorded_files = sorted(rerecorded_root.rglob("*.wav"))
        original_stems = {path.stem for path in files}
        rerecorded_stems = {
            path.stem.removesuffix("_rerecorded") for path in rerecorded_files
        }
        rerecorded = {
            "files": len(rerecorded_files),
            "paired_originals": len(original_stems & rerecorded_stems),
            "missing_original_for_rerecording": len(rerecorded_stems - original_stems),
            "originals_without_rerecording": len(original_stems - rerecorded_stems),
            "split_requirement": (
                "Each rerecording must inherit the split and group of its source recording."
            ),
        }

    comparison: dict[str, Any] | None = None
    if comparison_root is not None and comparison_root.exists():
        comparison_files = sorted(comparison_root.rglob("*.wav"))
        comparison_hashes = [
            hashlib.sha256(path.read_bytes()).hexdigest() for path in comparison_files
        ]
        comparison_unique_hashes = set(comparison_hashes)
        original_hashes = set(hashes)
        comparison = {
            "path_hint": "ml/datasets/DeepInfant/Data",
            "files": len(comparison_files),
            "unique_sha256_hashes": len(comparison_unique_hashes),
            "duplicate_files": len(comparison_files) - len(comparison_unique_hashes),
            "exact_original_hash_overlap": len(original_hashes & comparison_unique_hashes),
            "original_files_reproduced_percent": rounded(
                100 * len(original_hashes & comparison_unique_hashes) / len(original_hashes)
            ),
            "interpretation": (
                "This tree is not an independent evaluation dataset when it reproduces "
                "Donate-a-Cry recordings."
            ),
        }

    return {
        "unit_of_analysis": "source recording",
        "grouping_proxy": "app instance UUID (not a verified infant ID)",
        "total_files": len(records),
        "total_duration_s": rounded(sum(float(record["duration_s"]) for record in records)),
        "total_duration_h": rounded(
            sum(float(record["duration_s"]) for record in records) / 3600
        ),
        "unique_app_instance_uuids": len(
            {record["app_instance_uuid"] for record in records}
        ),
        "app_instance_uuids_with_multiple_classes": sum(
            len(class_names) > 1 for class_names in classes_by_group.values()
        ),
        "classes": by_class,
        "age_code_counts": dict(sorted(Counter(record["age"] for record in records).items())),
        "gender_counts": dict(sorted(Counter(record["gender"] for record in records).items())),
        "reason_code_counts": dict(
            sorted(Counter(record["reason"] for record in records).items())
        ),
        "audio_formats": [
            {
                "sample_rate_hz": sample_rate,
                "channels": channels,
                "sample_width_bytes": sample_width,
                "files": count,
            }
            for (sample_rate, channels, sample_width), count in sorted(format_counts.items())
        ],
        "exact_sha256_duplicate_groups": duplicate_groups,
        "folder_reason_mismatches": mismatches,
        "rerecorded_microphone_copy": rerecorded,
        "comparison_tree": comparison,
        "evaluation_warning": (
            "Split by app instance UUID before windowing or augmentation. The UUID identifies "
            "an app installation, so even this grouping cannot prove infant independence."
        ),
    }


def default_paths() -> tuple[Path, Path, Path]:
    datasets = Path(__file__).resolve().parents[1] / "datasets"
    original = (
        datasets
        / "donateacry-corpus"
        / "donateacry_corpus_cleaned_and_updated_data"
    )
    rerecorded = (
        datasets
        / "donateacry-corpus-rerecorded-mic"
        / "donateacry_corpus_cleaned_and_updated_data"
    )
    comparison = datasets / "DeepInfant" / "Data"
    return original, rerecorded, comparison


def main() -> None:
    default_original, default_rerecorded, default_comparison = default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", type=Path, default=default_original)
    parser.add_argument("--rerecorded-root", type=Path, default=default_rerecorded)
    parser.add_argument("--comparison-root", type=Path, default=default_comparison)
    parser.add_argument("--output", type=Path, help="Write the JSON report to this path.")
    args = parser.parse_args()

    report = audit(args.original_root, args.rerecorded_root, args.comparison_root)
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
