#!/usr/bin/env python3
"""Validate the prepared Raspberry Pi binary dataset before Colab training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import soundfile as sf

EXPECTED_SAMPLE_RATE = 16_000
STRONG_FRAME_COUNTS = {32_000, 80_000}
WEAK_FRAME_COUNTS = {80_000}
REQUIRED_FIELDS = {
    "example_id",
    "audio_path",
    "bag_id",
    "parent_id",
    "variant_id",
    "group_id",
    "label",
    "split",
    "source_name",
    "domain",
    "annotation_type",
    "valid_start_s",
    "valid_duration_s",
    "sample_weight",
    "hard_negative",
    "evaluation_eligible",
    "source_sha256",
    "prepared_sha256",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def validate(
    root: Path,
    *,
    verify_all_hashes: bool = True,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    manifest_path = root / "manifest.csv"
    if not manifest_path.is_file():
        return {
            "valid": False,
            "errors": ["manifest.csv is missing"],
            "warnings": warnings,
        }

    with manifest_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        records = list(reader)
    require(REQUIRED_FIELDS <= fields, "manifest fields are incomplete", errors)
    require(bool(records), "manifest contains no records", errors)

    example_ids: set[str] = set()
    audio_paths: set[str] = set()
    group_splits: defaultdict[str, set[str]] = defaultdict(set)
    parent_splits: defaultdict[str, set[str]] = defaultdict(set)
    bag_values: defaultdict[str, set[tuple[str, str, str, str]]] = defaultdict(set)
    weak_parent_weights: defaultdict[str, float] = defaultdict(float)
    prepared_hash_splits: defaultdict[str, set[str]] = defaultdict(set)
    prepared_hash_labels: defaultdict[str, set[str]] = defaultdict(set)
    source_hash_splits: defaultdict[str, set[str]] = defaultdict(set)
    counts = Counter()

    for index, record in enumerate(records, start=2):
        prefix = f"manifest row {index}"
        require(
            record["example_id"] not in example_ids,
            f"{prefix}: duplicate example_id",
            errors,
        )
        require(
            record["audio_path"] not in audio_paths,
            f"{prefix}: duplicate audio_path",
            errors,
        )
        example_ids.add(record["example_id"])
        audio_paths.add(record["audio_path"])

        split = record["split"]
        label = record["label"]
        annotation = record["annotation_type"]
        require(split in {"train", "val", "test"}, f"{prefix}: invalid split", errors)
        require(label in {"0", "1"}, f"{prefix}: invalid label", errors)
        require(
            annotation in {"strong_window", "weak_bag"},
            f"{prefix}: invalid annotation type",
            errors,
        )
        require(
            record["source_name"] != "infantcry_dbl",
            f"{prefix}: quarantined DBL row present",
            errors,
        )
        require(
            record["hard_negative"] != "1" or label == "0",
            f"{prefix}: positive row marked hard-negative",
            errors,
        )
        require(
            record["hard_negative"] != "True" or label == "0",
            f"{prefix}: positive row marked hard-negative",
            errors,
        )

        try:
            valid_start = float(record["valid_start_s"])
            valid_duration = float(record["valid_duration_s"])
            sample_weight = float(record["sample_weight"])
            require(valid_start >= 0.0, f"{prefix}: invalid valid_start_s", errors)
            require(
                0.0 < valid_duration <= 5.0,
                f"{prefix}: invalid valid_duration_s",
                errors,
            )
            require(
                sample_weight > 0.0, f"{prefix}: non-positive sample weight", errors
            )
            if annotation == "weak_bag":
                weak_parent_weights[record["parent_id"]] += sample_weight
        except ValueError:
            errors.append(f"{prefix}: invalid numeric field")

        group_splits[record["group_id"]].add(split)
        parent_splits[record["parent_id"]].add(split)
        bag_values[record["bag_id"]].add(
            (split, label, annotation, record["source_name"])
        )
        prepared_hash_splits[record["prepared_sha256"]].add(split)
        prepared_hash_labels[record["prepared_sha256"]].add(label)
        source_hash_splits[record["source_sha256"]].add(split)
        counts[f"{split}:{label}:{annotation}"] += 1

        audio_path = root / record["audio_path"]
        require(audio_path.is_file(), f"{prefix}: missing audio file", errors)
        if not audio_path.is_file():
            continue
        info = sf.info(audio_path)
        require(
            info.samplerate == EXPECTED_SAMPLE_RATE,
            f"{prefix}: audio is not 16 kHz",
            errors,
        )
        require(info.channels == 1, f"{prefix}: audio is not mono", errors)
        require(
            (
                info.frames in STRONG_FRAME_COUNTS
                if annotation == "strong_window"
                else info.frames in WEAK_FRAME_COUNTS
            ),
            (
                f"{prefix}: invalid frame count {info.frames} for "
                f"{annotation}"
            ),
            errors,
        )
        require(
            valid_start + valid_duration
            <= info.frames / EXPECTED_SAMPLE_RATE + 1e-6,
            f"{prefix}: valid region exceeds audio duration",
            errors,
        )
        require(info.subtype == "PCM_16", f"{prefix}: audio is not PCM16", errors)
        if verify_all_hashes:
            require(
                sha256(audio_path) == record["prepared_sha256"],
                f"{prefix}: prepared SHA-256 mismatch",
                errors,
            )
        processed = index - 1
        if processed % 500 == 0 or processed == len(records):
            print(
                f"Validated audio metadata and manifest hashes: "
                f"{processed}/{len(records)}",
                flush=True,
            )

    for group_id, splits in group_splits.items():
        require(
            len(splits) == 1,
            f"group {group_id} crosses splits: {sorted(splits)}",
            errors,
        )
    for parent_id, splits in parent_splits.items():
        require(
            len(splits) == 1,
            f"parent {parent_id} crosses splits: {sorted(splits)}",
            errors,
        )
    for bag_id, values in bag_values.items():
        require(
            len(values) == 1,
            f"bag {bag_id} has inconsistent metadata: {sorted(values)}",
            errors,
        )
    for parent_id, weight in weak_parent_weights.items():
        require(
            math.isclose(weight, 1.0, abs_tol=1e-5),
            f"weak parent {parent_id} weights sum to {weight}",
            errors,
        )
    for digest, splits in prepared_hash_splits.items():
        require(
            len(splits) == 1,
            f"prepared audio hash {digest} crosses splits: {sorted(splits)}",
            errors,
        )
    for digest, labels in prepared_hash_labels.items():
        require(
            len(labels) == 1,
            f"prepared audio hash {digest} has conflicting labels: {sorted(labels)}",
            errors,
        )
    for digest, splits in source_hash_splits.items():
        require(
            len(splits) == 1,
            f"source audio hash {digest} crosses splits: {sorted(splits)}",
            errors,
        )

    # A fixed evaluation set must contain both labels and every main domain.
    for split in ("train", "val", "test"):
        labels = {record["label"] for record in records if record["split"] == split}
        require(labels == {"0", "1"}, f"{split} does not contain both labels", errors)
    for split in ("val", "test"):
        domains = {record["domain"] for record in records if record["split"] == split}
        require(
            "target_microphone_rerecorded" in domains,
            f"{split} lacks target-microphone data",
            errors,
        )

    checksum_path = root / "checksums.sha256"
    require(checksum_path.is_file(), "checksums.sha256 is missing", errors)
    checksum_entries = 0
    if checksum_path.is_file():
        lines = checksum_path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            try:
                expected, relative = line.split("  ", 1)
            except ValueError:
                errors.append(f"invalid checksum line: {line}")
                continue
            target = root / relative
            require(target.is_file(), f"checksum target missing: {relative}", errors)
            if target.is_file() and verify_all_hashes:
                require(
                    sha256(target) == expected,
                    f"package checksum mismatch: {relative}",
                    errors,
                )
            checksum_entries += 1
            if checksum_entries % 1000 == 0 or checksum_entries == len(lines):
                print(
                    f"Verified package checksums: {checksum_entries}/{len(lines)}",
                    flush=True,
                )

    expected_files = {record["audio_path"] for record in records}
    actual_files = {
        path.relative_to(root).as_posix() for path in (root / "audio").rglob("*.wav")
    }
    require(
        expected_files == actual_files,
        (
            "manifest/audio file set mismatch: "
            f"missing={len(expected_files - actual_files)}, "
            f"extra={len(actual_files - expected_files)}"
        ),
        errors,
    )

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "manifest_rows": len(records),
        "audio_files": len(actual_files),
        "unique_bags": len(bag_values),
        "unique_parents": len(parent_splits),
        "unique_groups": len(group_splits),
        "counts": dict(sorted(counts.items())),
        "checksum_entries": checksum_entries,
        "verified_all_hashes": verify_all_hashes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument(
        "--skip-full-hash-verification",
        action="store_true",
        help="Validate relationships and audio metadata without recomputing SHA-256.",
    )
    args = parser.parse_args()
    result = validate(
        args.dataset_root,
        verify_all_hashes=not args.skip_full_hash_verification,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if result["valid"] else 1)


if __name__ == "__main__":
    main()
