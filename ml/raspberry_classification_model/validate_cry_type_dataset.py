#!/usr/bin/env python3
"""Validate the merged five-class cry-type dataset and all package hashes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import soundfile as sf


LABELS = ["belly_pain", "burping", "discomfort", "hungry", "tired"]
EXPECTED_RATE = 16_000
EXPECTED_FRAMES = 80_000
REQUIRED = {
    "example_id", "audio_path", "bag_id", "parent_id", "variant_id",
    "group_id", "source_name", "source_tier", "source_relpath",
    "source_label", "label", "label_index", "split", "cv_fold",
    "view_index", "view_start_s", "valid_duration_s", "source_duration_s",
    "is_derivative", "evaluation_eligible", "bag_weight", "license",
    "provenance_status", "source_sha256", "prepared_sha256",
}
BACKGROUND_REQUIRED = {
    "background_id", "audio_path", "source_name", "source_relpath",
    "duration_s", "license", "source_sha256", "prepared_sha256",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate(root: Path) -> dict[str, object]:
    errors: list[str] = []
    warnings: list[str] = []
    manifest = root / "manifest.csv"
    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if set(reader.fieldnames or ()) != REQUIRED:
            errors.append(
                f"Manifest fields differ: missing={sorted(REQUIRED - set(reader.fieldnames or []))}, "
                f"extra={sorted(set(reader.fieldnames or []) - REQUIRED)}"
            )
        rows = list(reader)
    if not rows:
        errors.append("Manifest is empty")

    ids: set[str] = set()
    group_splits: defaultdict[str, set[str]] = defaultdict(set)
    parent_labels: defaultdict[str, set[str]] = defaultdict(set)
    bag_metadata: defaultdict[str, set[tuple[str, ...]]] = defaultdict(set)
    source_hash_labels: defaultdict[str, set[str]] = defaultdict(set)
    source_hash_splits: defaultdict[str, set[str]] = defaultdict(set)
    bag_counts: Counter[tuple[str, str, str]] = Counter()
    bag_ids_seen: set[str] = set()
    parent_variants: defaultdict[str, set[str]] = defaultdict(set)
    parent_manifest_values: defaultdict[str, set[tuple[str, str, str]]] = defaultdict(set)
    tier1_parents: set[str] = set()

    for index, row in enumerate(rows, start=2):
        prefix = f"manifest row {index}"
        example_id = row["example_id"]
        if example_id in ids:
            errors.append(f"{prefix}: duplicate example_id {example_id}")
        ids.add(example_id)
        if row["label"] not in LABELS:
            errors.append(f"{prefix}: invalid label {row['label']!r}")
        elif int(row["label_index"]) != LABELS.index(row["label"]):
            errors.append(f"{prefix}: label index mismatch")
        if row["split"] not in {"train", "val", "test"}:
            errors.append(f"{prefix}: invalid split")
        if float(row["bag_weight"]) <= 0:
            errors.append(f"{prefix}: non-positive bag weight")
        valid = float(row["valid_duration_s"])
        if not 0 < valid <= 5.000001:
            errors.append(f"{prefix}: invalid valid duration {valid}")
        if int(row["view_index"]) < 0 or float(row["view_start_s"]) < 0:
            errors.append(f"{prefix}: invalid view position")

        group_splits[row["group_id"]].add(row["split"])
        parent_labels[row["parent_id"]].add(row["label"])
        parent_variants[row["parent_id"]].add(row["variant_id"])
        parent_manifest_values[row["parent_id"]].add(
            (row["label"], row["group_id"], row["split"])
        )
        if row["source_name"] == "infantcry_dbl_tier1":
            tier1_parents.add(row["parent_id"])
        source_hash_labels[row["source_sha256"]].add(row["label"])
        source_hash_splits[row["source_sha256"]].add(row["split"])
        bag_metadata[row["bag_id"]].add(
            (
                row["parent_id"], row["variant_id"], row["group_id"],
                row["source_name"], row["label"], row["split"], row["bag_weight"],
            )
        )
        if row["bag_id"] not in bag_ids_seen:
            bag_ids_seen.add(row["bag_id"])
            bag_counts[(row["split"], row["source_name"], row["label"])] += 1

        path = root / row["audio_path"]
        if not path.is_file():
            errors.append(f"{prefix}: missing audio {row['audio_path']}")
            continue
        info = sf.info(path)
        if info.samplerate != EXPECTED_RATE or info.channels != 1:
            errors.append(f"{prefix}: expected mono 16 kHz, got {info}")
        if info.frames != EXPECTED_FRAMES or info.subtype != "PCM_16":
            errors.append(
                f"{prefix}: expected {EXPECTED_FRAMES} PCM16 frames, "
                f"got {info.frames} {info.subtype}"
            )
        if sha256(path) != row["prepared_sha256"]:
            errors.append(f"{prefix}: prepared hash mismatch")
        if index % 500 == 0:
            print(f"Validated {index - 1}/{len(rows)} audio rows", flush=True)

    leaking = {group: splits for group, splits in group_splits.items() if len(splits) > 1}
    if leaking:
        errors.append(f"{len(leaking)} groups cross splits; first={next(iter(leaking.items()))}")
    conflicting_parents = {
        parent: labels for parent, labels in parent_labels.items() if len(labels) > 1
    }
    if conflicting_parents:
        errors.append(f"{len(conflicting_parents)} parent IDs have conflicting labels")
    conflicting_hashes = {
        digest: labels for digest, labels in source_hash_labels.items() if len(labels) > 1
    }
    if conflicting_hashes:
        errors.append(f"{len(conflicting_hashes)} exact source hashes have conflicting labels")
    leaking_hashes = {
        digest: splits for digest, splits in source_hash_splits.items() if len(splits) > 1
    }
    if leaking_hashes:
        errors.append(f"{len(leaking_hashes)} exact source hashes cross splits")
    inconsistent_bags = {bag: values for bag, values in bag_metadata.items() if len(values) > 1}
    if inconsistent_bags:
        errors.append(f"{len(inconsistent_bags)} bags contain inconsistent metadata")
    expected_tier1_variant_sets = {
        frozenset({"original", "target_mic_rerecorded"}),
        frozenset({"tier1_original", "target_mic_rerecorded"}),
    }
    incomplete_tier1_pairs = {
        parent: parent_variants[parent]
        for parent in tier1_parents
        if frozenset(parent_variants[parent]) not in expected_tier1_variant_sets
    }
    if incomplete_tier1_pairs:
        errors.append(
            f"{len(incomplete_tier1_pairs)} Tier-1 parents do not contain both "
            f"domain variants; first={next(iter(incomplete_tier1_pairs.items()))}"
        )

    split_assignments = root / "split_assignments.csv"
    assignment_rows: list[dict[str, str]] = []
    if split_assignments.is_file():
        with split_assignments.open(newline="", encoding="utf-8") as handle:
            assignment_rows = list(csv.DictReader(handle))
        assignment_parents = {row["parent_id"] for row in assignment_rows}
        if len(assignment_parents) != len(assignment_rows):
            errors.append("split_assignments.csv contains duplicate parent IDs")
        manifest_parents = set(parent_manifest_values)
        if frozenset(assignment_parents) not in {
            frozenset(tier1_parents),
            frozenset(manifest_parents),
        }:
            errors.append(
                "split_assignments.csv parents differ from both the Tier-1 and full "
                "manifest parent sets"
            )
        for row in assignment_rows:
            expected = {(row["label"], row["group_id"], row["split"])}
            if parent_manifest_values[row["parent_id"]] != expected:
                errors.append(
                    f"Split assignment differs from manifest for {row['parent_id']}"
                )
                break

    for split in ("train", "val", "test"):
        present = {label for (row_split, _, label), count in bag_counts.items() if row_split == split and count}
        missing = set(LABELS) - present
        if missing:
            errors.append(f"{split} is missing classes: {sorted(missing)}")
    nontrain_small = [
        row for row in rows
        if row["source_name"] == "mendeley_infants_cry_sound" and row["split"] != "train"
    ]
    if nontrain_small:
        errors.append("The small Mendeley corpus must remain training-only")

    background_rows: list[dict[str, str]] = []
    background_manifest = root / "background_manifest.csv"
    if background_manifest.is_file():
        with background_manifest.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if set(reader.fieldnames or ()) != BACKGROUND_REQUIRED:
                errors.append(
                    "Background manifest fields differ: "
                    f"missing={sorted(BACKGROUND_REQUIRED - set(reader.fieldnames or []))}, "
                    f"extra={sorted(set(reader.fieldnames or []) - BACKGROUND_REQUIRED)}"
                )
            background_rows = list(reader)
        background_ids: set[str] = set()
        for index, row in enumerate(background_rows, start=2):
            prefix = f"background row {index}"
            if row["background_id"] in background_ids:
                errors.append(f"{prefix}: duplicate background_id")
            background_ids.add(row["background_id"])
            path = root / row["audio_path"]
            if not path.is_file():
                errors.append(f"{prefix}: missing audio {row['audio_path']}")
                continue
            info = sf.info(path)
            if (
                info.samplerate != EXPECTED_RATE
                or info.channels != 1
                or info.frames <= 0
                or info.subtype != "PCM_16"
            ):
                errors.append(f"{prefix}: invalid prepared background {info}")
            expected_duration = float(row["duration_s"])
            if abs(expected_duration - info.duration) > 1.0 / EXPECTED_RATE:
                errors.append(f"{prefix}: duration mismatch")
            if sha256(path) != row["prepared_sha256"]:
                errors.append(f"{prefix}: prepared hash mismatch")
            if index % 500 == 0:
                print(
                    f"Validated {index - 1}/{len(background_rows)} background rows",
                    flush=True,
                )

    checksum_path = root / "checksums.sha256"
    checksum_entries = 0
    if not checksum_path.is_file():
        errors.append("Missing checksums.sha256")
    else:
        for line_number, line in enumerate(checksum_path.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            checksum_entries += 1
            expected, relative = line.split("  ", 1)
            path = root / relative
            if not path.is_file() or sha256(path) != expected:
                errors.append(f"checksum line {line_number}: mismatch for {relative}")
            if checksum_entries % 500 == 0:
                print(f"Verified {checksum_entries} package checksums", flush=True)

    summary = {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "manifest_rows": len(rows),
        "bags": len(bag_ids_seen),
        "groups": len(group_splits),
        "tier1_paired_parents": len(tier1_parents),
        "split_assignment_rows": len(assignment_rows),
        "background_files": len(background_rows),
        "background_counts": dict(
            sorted(Counter(row["source_name"] for row in background_rows).items())
        ),
        "checksum_entries": checksum_entries,
        "bag_counts": {
            f"{split}:{source}:{label}": count
            for (split, source, label), count in sorted(bag_counts.items())
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    args = parser.parse_args()
    result = validate(args.dataset_root)
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
