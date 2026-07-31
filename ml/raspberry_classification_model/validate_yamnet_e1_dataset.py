#!/usr/bin/env python3
"""Validate a generated YAMNet E1 dataset before uploading it to Colab."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import soundfile as sf


EXPECTED_FRAMES = 80_000
EXPECTED_SAMPLE_RATE = 16_000
EXPECTED_TYPE_LABELS = {
    "belly_pain",
    "burping",
    "discomfort",
    "hungry",
    "tired",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def partition(record: dict[str, str]) -> str:
    if record["fixed_split"] == "cv":
        return f"cv_fold_{record['cv_fold']}"
    return record["fixed_split"]


def require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def validate(root: Path, *, verify_all_hashes: bool = True) -> dict[str, object]:
    errors: list[str] = []
    warnings: list[str] = []
    manifest_path = root / "manifest.csv"
    require(manifest_path.is_file(), "manifest.csv is missing", errors)
    if errors:
        return {"valid": False, "errors": errors, "warnings": warnings}

    with manifest_path.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    require(bool(records), "manifest.csv has no records", errors)

    example_ids: set[str] = set()
    audio_paths: set[str] = set()
    group_partitions: defaultdict[str, set[str]] = defaultdict(set)
    parent_partitions: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    source_hash_partitions: defaultdict[str, set[str]] = defaultdict(set)
    prepared_hash_partitions: defaultdict[str, set[str]] = defaultdict(set)
    prepared_hash_labels: defaultdict[str, set[tuple[str, str]]] = defaultdict(set)
    parent_weights: defaultdict[tuple[str, str], float] = defaultdict(float)
    donate_group_folds: defaultdict[str, set[str]] = defaultdict(set)
    fold_types: defaultdict[str, set[str]] = defaultdict(set)

    for index, record in enumerate(records, start=2):
        prefix = f"manifest row {index}"
        example_id = record["example_id"]
        audio_path = record["audio_path"]
        require(example_id not in example_ids, f"{prefix}: duplicate example_id", errors)
        require(audio_path not in audio_paths, f"{prefix}: duplicate audio_path", errors)
        example_ids.add(example_id)
        audio_paths.add(audio_path)

        current_partition = partition(record)
        group_partitions[record["group_id"]].add(current_partition)
        parent_key = (record["source_dataset"], record["parent_id"])
        parent_partitions[parent_key].add(current_partition)
        source_hash_partitions[record["source_sha256"]].add(current_partition)
        prepared_hash_partitions[record["prepared_sha256"]].add(current_partition)
        prepared_hash_labels[record["prepared_sha256"]].add(
            (record["cry_label"], record["type_label"])
        )
        try:
            parent_weights[parent_key] += float(record["parent_view_weight"])
        except ValueError:
            errors.append(f"{prefix}: invalid parent_view_weight")

        source = record["source_dataset"]
        fixed_split = record["fixed_split"]
        type_label = record["type_label"]
        default_supervision = record["type_supervision_default"] == "1"
        research_supervision = record["type_supervision_research"] == "1"
        evaluation_eligible = record["evaluation_eligible"] == "1"

        require(record["cry_label"] in {"0", "1"}, f"{prefix}: invalid cry label", errors)
        if type_label:
            require(type_label in EXPECTED_TYPE_LABELS, f"{prefix}: invalid type label", errors)
        require(
            not default_supervision or source == "donateacry",
            f"{prefix}: default type supervision is not Donate-a-Cry",
            errors,
        )
        require(
            not research_supervision or source in {"donateacry", "infantcry_dbl"},
            f"{prefix}: unexpected research type supervision source",
            errors,
        )

        if source == "donateacry":
            require(fixed_split == "cv", f"{prefix}: Donate-a-Cry must use cv", errors)
            require(default_supervision, f"{prefix}: missing default type supervision", errors)
            require(evaluation_eligible, f"{prefix}: Donate-a-Cry must be evaluable", errors)
            donate_group_folds[record["group_id"]].add(record["cv_fold"])
            fold_types[record["cv_fold"]].add(type_label)
        elif source == "infantcry_dbl":
            require(fixed_split == "aux_train", f"{prefix}: DBL must be training-only", errors)
            require(not evaluation_eligible, f"{prefix}: DBL cannot be evaluation evidence", errors)
            require(not default_supervision, f"{prefix}: DBL default type mask must be off", errors)
        elif source == "binary_auxiliary":
            require(
                fixed_split in {"binary_train", "binary_val", "binary_test"},
                f"{prefix}: invalid binary fixed split",
                errors,
            )
            require(not type_label, f"{prefix}: binary auxiliary has a type label", errors)

        audio_file = root / audio_path
        require(audio_file.is_file(), f"{prefix}: missing {audio_path}", errors)
        if not audio_file.is_file():
            continue
        info = sf.info(audio_file)
        require(info.samplerate == EXPECTED_SAMPLE_RATE, f"{prefix}: sample rate is not 16 kHz", errors)
        require(info.channels == 1, f"{prefix}: audio is not mono", errors)
        require(info.frames == EXPECTED_FRAMES, f"{prefix}: audio is not five seconds", errors)
        require(info.subtype == "PCM_16", f"{prefix}: audio is not PCM16", errors)
        if verify_all_hashes:
            require(
                sha256(audio_file) == record["prepared_sha256"],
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

    for group_id, partitions in group_partitions.items():
        require(len(partitions) == 1, f"group {group_id} crosses partitions: {sorted(partitions)}", errors)
    for parent_key, partitions in parent_partitions.items():
        require(len(partitions) == 1, f"parent {parent_key} crosses partitions: {sorted(partitions)}", errors)
    for digest, partitions in prepared_hash_partitions.items():
        require(
            len(partitions) == 1,
            f"prepared audio hash {digest} crosses partitions: {sorted(partitions)}",
            errors,
        )
    for digest, labels in prepared_hash_labels.items():
        require(len(labels) == 1, f"prepared audio hash {digest} has conflicting labels: {sorted(labels)}", errors)
    for parent_key, total_weight in parent_weights.items():
        require(
            math.isclose(total_weight, 1.0, abs_tol=1e-5),
            f"parent {parent_key} weights sum to {total_weight}",
            errors,
        )
    for group_id, folds in donate_group_folds.items():
        require(len(folds) == 1, f"Donate-a-Cry group {group_id} crosses folds", errors)
    for fold in map(str, range(5)):
        require(fold_types[fold] == EXPECTED_TYPE_LABELS, f"fold {fold} lacks one or more type labels", errors)

    # Exact source files must not be reused between the fixed binary partitions.
    fixed_binary = {"binary_train", "binary_val", "binary_test"}
    for digest, partitions in source_hash_partitions.items():
        overlap = partitions & fixed_binary
        require(
            len(overlap) <= 1,
            f"source audio hash {digest} crosses binary partitions: {sorted(overlap)}",
            errors,
        )

    checksum_path = root / "checksums.sha256"
    require(checksum_path.is_file(), "checksums.sha256 is missing", errors)
    checksum_entries = 0
    if checksum_path.is_file():
        checksum_lines = checksum_path.read_text(encoding="utf-8").splitlines()
        for line in checksum_lines:
            expected, relative = line.split("  ", 1)
            path = root / relative
            require(path.is_file(), f"checksum target is missing: {relative}", errors)
            if path.is_file() and verify_all_hashes:
                require(sha256(path) == expected, f"package checksum mismatch: {relative}", errors)
            checksum_entries += 1
            if checksum_entries % 1000 == 0 or checksum_entries == len(checksum_lines):
                print(
                    f"Verified package checksums: {checksum_entries}/{len(checksum_lines)}",
                    flush=True,
                )

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "manifest_rows": len(records),
        "audio_files": len(audio_paths),
        "unique_parents": len(parent_partitions),
        "checksum_entries": checksum_entries,
        "verified_all_hashes": verify_all_hashes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument(
        "--skip-full-hash-verification",
        action="store_true",
        help="Validate structure without reading every file for SHA-256 verification.",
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
