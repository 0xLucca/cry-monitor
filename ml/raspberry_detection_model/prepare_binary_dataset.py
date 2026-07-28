#!/usr/bin/env python3
"""Derive the leakage-safe Raspberry Pi binary dataset from prepared local audio.

The source dataset already contains standardized five-second, mono, 16 kHz PCM16
views and verified hashes. This builder removes the quarantined InfantCry-DBL rows,
maps Donate-a-Cry grouped folds to one fixed split, preserves the binary auxiliary
splits, and hard-links audio into a self-contained upload package.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DATASET_VERSION = "raspberry_binary_v1"
DONATE_FOLD_SPLITS = {
    "0": "test",
    "1": "val",
    "2": "train",
    "3": "train",
    "4": "train",
}
BINARY_FIXED_SPLITS = {
    "binary_train": "train",
    "binary_val": "val",
    "binary_test": "test",
}
MANIFEST_FIELDS = [
    "example_id",
    "audio_path",
    "bag_id",
    "parent_id",
    "variant_id",
    "group_id",
    "label",
    "split",
    "source_name",
    "source_tier",
    "source_partition",
    "source_relpath",
    "domain",
    "annotation_type",
    "view_index",
    "valid_start_s",
    "valid_duration_s",
    "sample_weight",
    "hard_negative",
    "mining_score",
    "evaluation_eligible",
    "license_status",
    "provenance_status",
    "source_sha256",
    "prepared_sha256",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_id(*parts: object, length: int = 24) -> str:
    text = "\x1f".join(str(part) for part in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def split_for(record: dict[str, str]) -> str | None:
    fixed = record["fixed_split"]
    if fixed == "cv" and record["source_dataset"] == "donateacry":
        return DONATE_FOLD_SPLITS[record["cv_fold"]]
    return BINARY_FIXED_SPLITS.get(fixed)


def annotation_for(record: dict[str, str]) -> str:
    if record["source_dataset"] == "donateacry":
        return "weak_bag"
    return "strong_window"


def domain_for(record: dict[str, str]) -> str:
    if record["source_dataset"] == "donateacry":
        if record["variant_id"] == "target_mic_rerecorded":
            return "target_microphone_rerecorded"
        return "public_clean"
    tier = record["source_tier"]
    if tier == "target_mic_rerecorded_noncry":
        return "target_microphone_rerecorded"
    return "public_clean"


def valid_start(record: dict[str, str]) -> float:
    valid = float(record["view_valid_duration_s"])
    return max(0.0, (5.0 - valid) / 2.0) if valid < 5.0 else 0.0


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def write_dataset_card(output_root: Path, summary: dict[str, Any]) -> None:
    counts = summary["counts_by_split_label"]
    text = f"""# Raspberry Pi Binary Cry Dataset

Version: `{DATASET_VERSION}`

This is a derived, research-only package for training the Raspberry Pi
`cry`/`non_cry` confirmation model.

## Construction

- Source package: `yamnet_e1_prepared_v1`
- Audio: five seconds, mono, 16 kHz, PCM16
- Donate-a-Cry folds: fold 0 test, fold 1 validation, folds 2–4 training
- InfantCry-DBL: excluded by default because provenance and rights are quarantined
- Original/rerecorded Donate-a-Cry variants remain in the same group and split
- Fixed ESP32 v3 binary partitions and hard-negative metadata are preserved

## Counts

| Split | Cry views | Non-cry views |
|---|---:|---:|
| train | {counts.get("train:1", 0)} | {counts.get("train:0", 0)} |
| val | {counts.get("val:1", 0)} | {counts.get("val:0", 0)} |
| test | {counts.get("test:1", 0)} | {counts.get("test:0", 0)} |

Multiple views sharing a `bag_id` form one weakly labelled recording-level example.
Training and evaluation must aggregate those views before computing the bag loss or
metrics.

## Licence and provenance warning

This package combines sources with different terms. Donate-a-Cry uses ODbL 1.0 and a
Database Contents License. ESC-50 and UrbanSound8K are non-commercial. ICSD metadata
states that source-audio copyright requires review. Consult each manifest row before
redistributing audio or a derived model.

The dataset is not medical evidence. Labels represent cry presence, not a diagnosis
or reason for crying.
"""
    (output_root / "DATASET_CARD.md").write_text(text, encoding="utf-8")


def build(source_root: Path, output_root: Path) -> dict[str, Any]:
    manifest_path = source_root / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        source_records = list(csv.DictReader(handle))

    output_root.mkdir(parents=True, exist_ok=True)
    output_records: list[dict[str, Any]] = []
    excluded = Counter()
    counts = Counter()
    for source_record in source_records:
        if source_record["source_dataset"] == "infantcry_dbl":
            excluded["infantcry_dbl"] += 1
            continue
        split = split_for(source_record)
        if split is None:
            excluded[f"unsupported_split:{source_record['fixed_split']}"] += 1
            continue

        source_audio = source_root / source_record["audio_path"]
        if not source_audio.is_file():
            raise FileNotFoundError(source_audio)

        source_name = (
            source_record["variant_id"]
            if source_record["source_dataset"] == "donateacry"
            else source_record["source_tier"]
        )
        if source_record["source_dataset"] == "donateacry":
            # The start/end views are alternative observations of the same weakly
            # labelled recording variant and therefore form one MIL bag.
            bag_id = f"weak:{source_record['parent_id']}|{source_record['variant_id']}"
        else:
            # Every selected auxiliary row is a strongly labelled window. Several
            # windows with different labels can legitimately originate from one
            # long recording, so parent_id must not be used as the bag identity.
            # group_id and parent_id are still retained for leakage checks.
            bag_id = f"strong:{source_record['example_id']}"
        example_id = stable_id(
            DATASET_VERSION,
            source_record["example_id"],
            split,
        )
        relative_audio = (
            Path("audio") / split / source_record["cry_label"] / f"{example_id}.wav"
        )
        link_or_copy(source_audio, output_root / relative_audio)

        record = {
            "example_id": example_id,
            "audio_path": relative_audio.as_posix(),
            "bag_id": bag_id,
            "parent_id": source_record["parent_id"],
            "variant_id": source_record["variant_id"],
            "group_id": source_record["group_id"],
            "label": source_record["cry_label"],
            "split": split,
            "source_name": source_name,
            "source_tier": source_record["source_tier"],
            "source_partition": source_record["source_partition"],
            "source_relpath": source_record["source_relpath"],
            "domain": domain_for(source_record),
            "annotation_type": annotation_for(source_record),
            "view_index": source_record["view_index"],
            "valid_start_s": round(valid_start(source_record), 6),
            "valid_duration_s": source_record["view_valid_duration_s"],
            "sample_weight": source_record["parent_view_weight"],
            "hard_negative": source_record["hard_negative"],
            "mining_score": source_record["mining_score"],
            "evaluation_eligible": source_record["evaluation_eligible"],
            "license_status": source_record["license_status"],
            "provenance_status": source_record["provenance_status"],
            "source_sha256": source_record["source_sha256"],
            "prepared_sha256": source_record["prepared_sha256"],
        }
        output_records.append(record)
        counts[f"{split}:{source_record['cry_label']}"] += 1
    # Normalize only Donate-a-Cry recording families across original/rerecorded
    # variants and start/end views. Strongly labelled auxiliary windows are separate
    # supervised examples and retain unit weight.
    parent_indices: defaultdict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(output_records):
        if record["annotation_type"] == "weak_bag":
            parent_indices[str(record["parent_id"])].append(index)
        else:
            record["sample_weight"] = 1.0
    for indices in parent_indices.values():
        weight = 1.0 / len(indices)
        for index in indices:
            output_records[index]["sample_weight"] = round(weight, 8)

    output_records.sort(
        key=lambda row: (
            row["split"],
            int(row["label"]),
            row["source_name"],
            row["bag_id"],
            int(row["view_index"]),
        )
    )
    with (output_root / "manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(output_records)

    bag_counts = Counter()
    for record in output_records:
        bag_counts[(record["bag_id"], record["split"], record["label"])] += 1
    counts_by_split_label_bags = Counter(
        f"{split}:{label}" for _, split, label in bag_counts
    )
    summary = {
        "version": DATASET_VERSION,
        "source_root": str(source_root.resolve()),
        "manifest_rows": len(output_records),
        "unique_bags": len(bag_counts),
        "unique_groups": len({record["group_id"] for record in output_records}),
        "counts_by_split_label": dict(sorted(counts.items())),
        "bag_counts_by_split_label": dict(sorted(counts_by_split_label_bags.items())),
        "counts_by_source": dict(
            sorted(
                Counter(
                    f"{record['split']}:{record['label']}:{record['source_name']}"
                    for record in output_records
                ).items()
            )
        ),
        "counts_by_annotation_type": dict(
            sorted(
                Counter(record["annotation_type"] for record in output_records).items()
            )
        ),
        "excluded_rows": dict(sorted(excluded.items())),
        "donate_fold_mapping": DONATE_FOLD_SPLITS,
    }
    (output_root / "build_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_dataset_card(output_root, summary)

    checksum_paths = [Path(record["audio_path"]) for record in output_records] + [
        Path("manifest.csv"),
        Path("build_summary.json"),
        Path("DATASET_CARD.md"),
    ]
    known_audio_hashes = {
        str(record["audio_path"]): str(record["prepared_sha256"])
        for record in output_records
    }
    with (output_root / "checksums.sha256").open("w", encoding="utf-8") as handle:
        for relative in checksum_paths:
            path = output_root / relative
            known = known_audio_hashes.get(relative.as_posix())
            handle.write(f"{known or sha256(path)}  {relative.as_posix()}\n")

    return summary


def main() -> None:
    model_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=(
            model_root.parent
            / "raspberry_classification_model"
            / "generated"
            / "yamnet_e1_prepared_v1"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=model_root / "generated" / DATASET_VERSION,
    )
    args = parser.parse_args()
    summary = build(args.source_root, args.output_root)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
