#!/usr/bin/env python3
"""Build the Tier-1-only paired cry-type dataset for the V2 classifier.

Every InfantCry-DBL Tier-1 source is retained. Its clean original and target-
microphone rerecording are separate domain variants, but they always share a
split group. Exact duplicate originals are also forced into the same split.
Environmental recordings are packaged only as train-time mixing material.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import soundfile as sf

from audit_infantcry_dbl import DBL_TO_TYPE, actual_path_for_row, locate_dataset_root
from prepare_cry_type_dataset_v1 import (
    MANIFEST_FIELDS,
    SEED,
    TARGET_SAMPLE_RATE,
    TYPE_LABELS,
    TYPE_TO_INDEX,
    VIEW_SECONDS,
    Writer,
    read_audio,
    sha256,
    stable_id,
)


SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLIT_TO_FOLD = {"test": 0, "val": 1, "train": 2}
ASSIGNMENT_FIELDS = [
    "parent_id",
    "label",
    "source_label",
    "original_relpath",
    "rerecorded_relpath",
    "group_id",
    "split",
    "cv_fold",
    "original_sha256",
    "rerecorded_sha256",
]
BACKGROUND_FIELDS = [
    "background_id",
    "audio_path",
    "source_name",
    "source_relpath",
    "duration_s",
    "license",
    "source_sha256",
    "prepared_sha256",
]


def deterministic_rank(seed: int, label: str, group_id: str) -> str:
    return hashlib.sha256(f"{seed}\x1f{label}\x1f{group_id}".encode()).hexdigest()


def assign_splits(items: list[dict[str, str]], seed: int) -> dict[str, str]:
    """Create a deterministic 70/15/15 stratified group split."""
    grouped: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for item in items:
        grouped[item["group_id"]].append(item)
    group_labels: dict[str, str] = {}
    for group_id, members in grouped.items():
        labels = {member["label"] for member in members}
        if len(labels) != 1:
            raise ValueError(f"Split group has conflicting labels: {group_id} -> {labels}")
        group_labels[group_id] = next(iter(labels))

    by_label: defaultdict[str, list[str]] = defaultdict(list)
    for group_id, label in group_labels.items():
        by_label[label].append(group_id)

    assignments: dict[str, str] = {}
    for label in TYPE_LABELS:
        groups = sorted(
            by_label[label],
            key=lambda group_id: deterministic_rank(seed, label, group_id),
        )
        if len(groups) < 7:
            raise ValueError(f"Not enough {label} groups for a 70/15/15 split")
        train_count = round(len(groups) * SPLIT_RATIOS["train"])
        val_count = round(len(groups) * SPLIT_RATIOS["val"])
        for index, group_id in enumerate(groups):
            if index < train_count:
                split = "train"
            elif index < train_count + val_count:
                split = "val"
            else:
                split = "test"
            assignments[group_id] = split
    if set(assignments) != set(grouped):
        raise AssertionError("Not every Tier-1 group received a split")
    return assignments


def tier1_items(dbl_root: Path, rerecorded_root: Path) -> tuple[Path, list[dict[str, str]]]:
    root = locate_dataset_root(dbl_root)
    with (root / "metadata.csv").open(newline="", encoding="utf-8") as handle:
        metadata = [row for row in csv.DictReader(handle) if row["tier"] == "1"]
    items: list[dict[str, str]] = []
    originals_by_hash: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for row in metadata:
        original = actual_path_for_row(root, row)
        rerecorded = rerecorded_root / row["class"] / f"{original.stem}_rerecorded.wav"
        if not original.is_file():
            raise FileNotFoundError(f"Missing Tier-1 original: {original}")
        if not rerecorded.is_file():
            raise FileNotFoundError(f"Missing Tier-1 rerecording: {rerecorded}")
        original_digest = sha256(original)
        item = {
            "original": str(original),
            "rerecorded": str(rerecorded),
            "original_sha256": original_digest,
            "rerecorded_sha256": sha256(rerecorded),
            "source_label": row["class"],
            "label": DBL_TO_TYPE[row["class"]],
            "parent_id": f"tier1:{row['class']}:{original.stem.lower()}",
            "original_relpath": original.relative_to(root).as_posix(),
            "rerecorded_relpath": rerecorded.relative_to(rerecorded_root).as_posix(),
        }
        originals_by_hash[original_digest].append(item)
        items.append(item)

    for digest, members in originals_by_hash.items():
        group_id = (
            f"tier1:exact:{digest}"
            if len(members) > 1
            else f"tier1:source:{stable_id(members[0]['original_relpath'])}"
        )
        for member in members:
            member["group_id"] = group_id
    return root, items


def add_tier1_pairs(
    writer: Writer,
    source_root: Path,
    rerecorded_root: Path,
    items: list[dict[str, str]],
    assignments: dict[str, str],
) -> list[dict[str, str]]:
    assignment_rows: list[dict[str, str]] = []
    for item in sorted(items, key=lambda value: value["original_relpath"]):
        split = assignments[item["group_id"]]
        fold = SPLIT_TO_FOLD[split]
        variants = [
            ("original", Path(item["original"]), source_root, False),
            (
                "target_mic_rerecorded",
                Path(item["rerecorded"]),
                rerecorded_root,
                True,
            ),
        ]
        for variant_id, path, variant_root, derivative in variants:
            writer.add_source(
                source_path=path,
                source_name="infantcry_dbl_tier1",
                source_tier="tier_1_confirmed_dunstan",
                source_root=variant_root,
                source_label=item["source_label"],
                label=item["label"],
                parent_id=item["parent_id"],
                variant_id=variant_id,
                group_id=item["group_id"],
                split=split,
                fold=fold,
                derivative=derivative,
                evaluation_eligible=True,
                bag_weight=1.0,
                license_name="InfantCry_DBL_deposit_CC_BY_4.0",
                provenance_status=(
                    "tier1_declared_dunstan_source_original"
                    if variant_id == "original"
                    else "tier1_declared_dunstan_source_target_mic_rerecord"
                ),
            )
        assignment_rows.append(
            {
                "parent_id": item["parent_id"],
                "label": item["label"],
                "source_label": item["source_label"],
                "original_relpath": item["original_relpath"],
                "rerecorded_relpath": item["rerecorded_relpath"],
                "group_id": item["group_id"],
                "split": split,
                "cv_fold": str(fold),
                "original_sha256": item["original_sha256"],
                "rerecorded_sha256": item["rerecorded_sha256"],
            }
        )
    return assignment_rows


def background_source(path: Path) -> tuple[str, str]:
    lower = path.name.lower()
    if lower.startswith("urbansound8k_"):
        return "urbansound8k_target_mic", "CC_BY_NC_3.0"
    if lower.startswith("esc50_"):
        return "esc50_target_mic", "CC_BY_NC_3.0"
    return "other_target_mic_noncry", "repository_source_terms_apply"


def add_backgrounds(output_root: Path, background_root: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    paths = sorted(background_root.rglob("*.wav"))
    if not paths:
        raise FileNotFoundError(f"No background WAVs under {background_root}")
    for index, path in enumerate(paths, start=1):
        source_name, license_name = background_source(path)
        audio = read_audio(path)
        if not audio.size:
            raise ValueError(f"Empty background recording: {path}")
        background_id = f"bg_{stable_id(source_name, path.relative_to(background_root))}"
        relative = Path("background") / source_name / f"{background_id}.wav"
        destination = output_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        sf.write(destination, audio, TARGET_SAMPLE_RATE, subtype="PCM_16")
        records.append(
            {
                "background_id": background_id,
                "audio_path": relative.as_posix(),
                "source_name": source_name,
                "source_relpath": path.relative_to(background_root).as_posix(),
                "duration_s": f"{len(audio) / TARGET_SAMPLE_RATE:.6f}",
                "license": license_name,
                "source_sha256": sha256(path),
                "prepared_sha256": sha256(destination),
            }
        )
        if index % 500 == 0 or index == len(paths):
            print(f"Prepared background files: {index}/{len(paths)}", flush=True)
    return records


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_package(
    writer: Writer,
    assignment_rows: list[dict[str, str]],
    background_rows: list[dict[str, str]],
    seed: int,
) -> dict[str, object]:
    records = sorted(
        writer.records,
        key=lambda row: (
            row["split"],
            row["label"],
            row["parent_id"],
            row["variant_id"],
            row["view_index"],
        ),
    )
    manifest = writer.output_root / "manifest.csv"
    write_csv(manifest, MANIFEST_FIELDS, records)
    assignments_path = writer.output_root / "split_assignments.csv"
    write_csv(assignments_path, ASSIGNMENT_FIELDS, assignment_rows)
    background_manifest = writer.output_root / "background_manifest.csv"
    write_csv(background_manifest, BACKGROUND_FIELDS, background_rows)

    label_map_path = writer.output_root / "label_map.json"
    label_map_path.write_text(
        json.dumps({"labels": TYPE_LABELS, "label_to_index": TYPE_TO_INDEX}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    parent_counts = Counter((row["split"], row["label"]) for row in assignment_rows)
    variant_counts = Counter(
        (row["split"], row["label"], row["variant_id"])
        for row in records
        if int(row["view_index"]) == 0
    )
    background_counts = Counter(row["source_name"] for row in background_rows)
    duplicate_groups = Counter(row["group_id"] for row in assignment_rows)
    summary: dict[str, object] = {
        "schema_version": 2,
        "seed": seed,
        "sample_rate_hz": TARGET_SAMPLE_RATE,
        "view_duration_s": VIEW_SECONDS,
        "labels": TYPE_LABELS,
        "source_recordings": len(assignment_rows),
        "domain_variants": 2,
        "bags": len({row["bag_id"] for row in records}),
        "manifest_rows": len(records),
        "split_ratios": SPLIT_RATIOS,
        "parent_counts": {
            f"{split}:{label}": count
            for (split, label), count in sorted(parent_counts.items())
        },
        "variant_counts": {
            f"{split}:{label}:{variant}": count
            for (split, label, variant), count in sorted(variant_counts.items())
        },
        "background_files": len(background_rows),
        "background_counts": dict(sorted(background_counts.items())),
        "exact_duplicate_groups_retained": sum(
            count > 1 for count in duplicate_groups.values()
        ),
        "augmentation_policy": (
            "No augmented cry files are stored. Background mixing and all other "
            "waveform/spectrogram transforms run only in the training loader."
        ),
    }
    summary_path = writer.output_root / "build_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    card = writer.output_root / "DATASET_CARD.md"
    card.write_text(
        "# InfantCry-DBL Tier-1 paired cry-type dataset V2\n\n"
        "This package contains all 337 Tier-1 Dunstan-labelled sources and all 337 "
        "target-microphone rerecordings. Nothing is deduplicated or filtered. Each "
        "original/rerecorded pair shares one parent and split group. The one exact "
        "duplicate source family is retained but constrained to a single split.\n\n"
        "The fixed split is deterministic, label-stratified, and approximately "
        "70/15/15. Validation and test audio are never augmented. Deployment model "
        "selection, calibration, and primary reporting use the held-out target-"
        "microphone variant.\n\n"
        "The background pool contains microphone-rerecorded UrbanSound8K and ESC-50 "
        "non-cry material. It is used only for online train-time mixing and never as "
        "cry-type supervision. UrbanSound8K and ESC-50 are CC BY-NC 3.0.\n\n"
        "The five outputs represent Dunstan acoustic-pattern guidance, not verified "
        "physiological causes or clinical diagnoses.\n",
        encoding="utf-8",
    )

    checksum_targets = [
        manifest,
        assignments_path,
        background_manifest,
        label_map_path,
        summary_path,
        card,
    ]
    checksum_targets.extend(sorted(writer.audio_root.rglob("*.wav")))
    checksum_targets.extend(sorted((writer.output_root / "background").rglob("*.wav")))
    checksums = writer.output_root / "checksums.sha256"
    with checksums.open("w", encoding="utf-8") as handle:
        for index, path in enumerate(checksum_targets, start=1):
            handle.write(
                f"{sha256(path)}  {path.relative_to(writer.output_root).as_posix()}\n"
            )
            if index % 500 == 0 or index == len(checksum_targets):
                print(f"Hashed package files: {index}/{len(checksum_targets)}", flush=True)
    return summary


def main() -> None:
    project = Path(__file__).resolve().parent
    datasets = project.parent / "datasets"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dbl-root", type=Path, default=datasets / "infantcry-dbl-v1")
    parser.add_argument(
        "--rerecorded-root",
        type=Path,
        default=datasets / "infantcry-dbl-tier1-rerecorded-mic",
    )
    parser.add_argument(
        "--background-root",
        type=Path,
        default=(
            datasets
            / "esp32_trigger_dataset_rerecorded_mic_noncry_random_run"
            / "non_cry"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=project / "generated" / "cry_type_tier1_paired_v2",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    for required in (args.dbl_root, args.rerecorded_root, args.background_root):
        if not required.is_dir():
            raise FileNotFoundError(f"Missing input directory: {required}")
    if args.output_root.exists():
        raise FileExistsError(
            f"Output already exists; choose a new directory or remove it explicitly: "
            f"{args.output_root}"
        )
    writer = Writer(args.output_root)
    source_root, items = tier1_items(args.dbl_root, args.rerecorded_root)
    assignments = assign_splits(items, args.seed)
    assignment_rows = add_tier1_pairs(
        writer, source_root, args.rerecorded_root, items, assignments
    )
    background_rows = add_backgrounds(args.output_root, args.background_root)
    summary = write_package(writer, assignment_rows, background_rows, args.seed)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
