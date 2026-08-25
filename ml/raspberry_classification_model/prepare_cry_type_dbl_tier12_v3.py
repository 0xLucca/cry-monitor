#!/usr/bin/env python3
"""Build the combined InfantCry-DBL Tier 1 + Tier 2 V3 dataset.

Tier 1 originals remain paired with their target-microphone rerecordings. Tier 2
adds only novel exact-audio content. Exact duplicates are either grouped or
removed, and exact audio carrying contradictory labels is quarantined.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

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
from prepare_cry_type_tier1_v2 import (
    BACKGROUND_FIELDS,
    SPLIT_RATIOS,
    SPLIT_TO_FOLD,
    add_backgrounds,
    write_csv,
)


PACKAGE_NAME = "cry_type_dbl_tier12_v3"
ASSIGNMENT_FIELDS = [
    "parent_id",
    "label",
    "source_label",
    "source_tier",
    "source_relpath",
    "rerecorded_relpath",
    "group_id",
    "split",
    "cv_fold",
    "source_sha256",
    "rerecorded_sha256",
    "source_sample_rate_hz",
    "source_channels",
]
EXCLUSION_FIELDS = [
    "tier",
    "source_label",
    "label",
    "source_relpath",
    "source_sha256",
    "reason",
    "conflicting_labels",
    "retained_source_relpath",
]


def deterministic_rank(seed: int, label: str, tier: str, group_id: str) -> str:
    payload = f"{seed}\x1f{label}\x1f{tier}\x1f{group_id}".encode()
    return hashlib.sha256(payload).hexdigest()


def assign_splits(items: list[dict[str, Any]], seed: int) -> dict[str, str]:
    """Create a deterministic 70/15/15 split stratified by label and tier."""
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        grouped[item["group_id"]].append(item)

    group_metadata: dict[str, tuple[str, str]] = {}
    for group_id, members in grouped.items():
        labels = {member["label"] for member in members}
        tiers = {member["source_tier"] for member in members}
        if len(labels) != 1 or len(tiers) != 1:
            raise ValueError(
                f"Split group has inconsistent metadata: {group_id} -> "
                f"labels={labels}, tiers={tiers}"
            )
        group_metadata[group_id] = (next(iter(labels)), next(iter(tiers)))

    strata: defaultdict[tuple[str, str], list[str]] = defaultdict(list)
    for group_id, metadata in group_metadata.items():
        strata[metadata].append(group_id)

    assignments: dict[str, str] = {}
    for label in TYPE_LABELS:
        for tier in ("tier1", "tier2"):
            groups = sorted(
                strata[(label, tier)],
                key=lambda group_id: deterministic_rank(seed, label, tier, group_id),
            )
            if len(groups) < 7:
                raise ValueError(
                    f"Not enough groups in split stratum {label}:{tier}: {len(groups)}"
                )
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
        missing = set(grouped) - set(assignments)
        raise AssertionError(f"Not every source group received a split: {missing}")
    return assignments


def load_items(
    dbl_root: Path,
    rerecorded_root: Path,
) -> tuple[Path, list[dict[str, Any]], list[dict[str, str]], dict[str, int]]:
    root = locate_dataset_root(dbl_root)
    with (root / "metadata.csv").open(newline="", encoding="utf-8") as handle:
        metadata = list(csv.DictReader(handle))

    records: list[dict[str, Any]] = []
    by_hash: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in metadata:
        path = actual_path_for_row(root, row)
        if not path.is_file():
            raise FileNotFoundError(f"Missing InfantCry-DBL source: {path}")
        digest = sha256(path)
        record = {
            "row": row,
            "path": path,
            "digest": digest,
            "label": DBL_TO_TYPE[row["class"]],
            "source_relpath": path.relative_to(root).as_posix(),
        }
        records.append(record)
        by_hash[digest].append(record)

    conflict_hashes = {
        digest
        for digest, members in by_hash.items()
        if len({member["label"] for member in members}) > 1
    }
    exclusions: list[dict[str, str]] = []
    for digest in sorted(conflict_hashes):
        labels = sorted({member["label"] for member in by_hash[digest]})
        for member in sorted(by_hash[digest], key=lambda value: value["source_relpath"]):
            exclusions.append(
                {
                    "tier": member["row"]["tier"],
                    "source_label": member["row"]["class"],
                    "label": member["label"],
                    "source_relpath": member["source_relpath"],
                    "source_sha256": digest,
                    "reason": "exact_audio_conflicting_labels",
                    "conflicting_labels": ";".join(labels),
                    "retained_source_relpath": "",
                }
            )

    tier1_records = [
        record
        for record in records
        if record["row"]["tier"] == "1" and record["digest"] not in conflict_hashes
    ]
    tier1_by_hash: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in tier1_records:
        tier1_by_hash[record["digest"]].append(record)

    items: list[dict[str, Any]] = []
    for record in tier1_records:
        row = record["row"]
        rerecorded = (
            rerecorded_root
            / row["class"]
            / f"{record['path'].stem}_rerecorded.wav"
        )
        if not rerecorded.is_file():
            raise FileNotFoundError(f"Missing Tier 1 rerecording: {rerecorded}")
        info = sf.info(record["path"])
        members = tier1_by_hash[record["digest"]]
        group_id = (
            f"dbl:exact:{record['digest']}"
            if len(members) > 1
            else f"dbl:tier1:{stable_id(record['source_relpath'])}"
        )
        items.append(
            {
                "path": record["path"],
                "rerecorded": rerecorded,
                "digest": record["digest"],
                "rerecorded_digest": sha256(rerecorded),
                "source_label": row["class"],
                "label": record["label"],
                "source_tier": "tier1",
                "source_relpath": record["source_relpath"],
                "rerecorded_relpath": rerecorded.relative_to(rerecorded_root).as_posix(),
                "parent_id": f"tier1:{row['class']}:{record['path'].stem.lower()}",
                "group_id": group_id,
                "sample_rate_hz": int(info.samplerate),
                "channels": int(info.channels),
            }
        )

    retained_by_hash = {
        digest: sorted(members, key=lambda value: value["source_relpath"])[0]
        for digest, members in tier1_by_hash.items()
    }
    retained_tier2_by_hash: dict[str, dict[str, Any]] = {}
    for record in sorted(
        (
            record
            for record in records
            if record["row"]["tier"] == "2"
            and record["digest"] not in conflict_hashes
        ),
        key=lambda value: value["source_relpath"],
    ):
        digest = record["digest"]
        retained = retained_by_hash.get(digest)
        if retained is not None:
            exclusions.append(
                {
                    "tier": "2",
                    "source_label": record["row"]["class"],
                    "label": record["label"],
                    "source_relpath": record["source_relpath"],
                    "source_sha256": digest,
                    "reason": "exact_duplicate_of_retained_tier1",
                    "conflicting_labels": "",
                    "retained_source_relpath": retained["source_relpath"],
                }
            )
            continue
        retained = retained_tier2_by_hash.get(digest)
        if retained is not None:
            exclusions.append(
                {
                    "tier": "2",
                    "source_label": record["row"]["class"],
                    "label": record["label"],
                    "source_relpath": record["source_relpath"],
                    "source_sha256": digest,
                    "reason": "exact_duplicate_of_retained_tier2",
                    "conflicting_labels": "",
                    "retained_source_relpath": retained["source_relpath"],
                }
            )
            continue
        retained_tier2_by_hash[digest] = record
        info = sf.info(record["path"])
        row = record["row"]
        items.append(
            {
                "path": record["path"],
                "rerecorded": None,
                "digest": digest,
                "rerecorded_digest": "",
                "source_label": row["class"],
                "label": record["label"],
                "source_tier": "tier2",
                "source_relpath": record["source_relpath"],
                "rerecorded_relpath": "",
                "parent_id": f"tier2:{row['class']}:{record['path'].stem.lower()}",
                "group_id": f"dbl:tier2:{stable_id(record['source_relpath'])}",
                "sample_rate_hz": int(info.samplerate),
                "channels": int(info.channels),
            }
        )

    exclusion_counts = Counter(row["reason"] for row in exclusions)
    audit_counts = {
        "raw_metadata_rows": len(metadata),
        "conflicting_hash_groups": len(conflict_hashes),
        **dict(sorted(exclusion_counts.items())),
    }
    return root, items, exclusions, audit_counts


def add_sources(
    writer: Writer,
    source_root: Path,
    rerecorded_root: Path,
    items: list[dict[str, Any]],
    assignments: dict[str, str],
) -> list[dict[str, str]]:
    assignment_rows: list[dict[str, str]] = []
    for item in sorted(items, key=lambda value: value["source_relpath"]):
        split = assignments[item["group_id"]]
        fold = SPLIT_TO_FOLD[split]
        if item["source_tier"] == "tier1":
            variants = [
                (
                    "tier1_original",
                    item["path"],
                    source_root,
                    False,
                    "tier1_declared_dunstan_source_original",
                ),
                (
                    "target_mic_rerecorded",
                    item["rerecorded"],
                    rerecorded_root,
                    True,
                    "tier1_declared_dunstan_source_target_mic_rerecord",
                ),
            ]
            source_name = "infantcry_dbl_tier1"
            source_tier = "tier_1_confirmed_dunstan"
        else:
            variants = [
                (
                    "tier2_original",
                    item["path"],
                    source_root,
                    False,
                    "tier2_assumed_equivalent_dunstan_label_unconfirmed_source",
                )
            ]
            source_name = "infantcry_dbl_tier2"
            source_tier = "tier_2_assumed_equivalent_label"

        for variant_id, path, variant_root, derivative, provenance in variants:
            writer.add_source(
                source_path=path,
                source_name=source_name,
                source_tier=source_tier,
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
                provenance_status=provenance,
            )

        assignment_rows.append(
            {
                "parent_id": item["parent_id"],
                "label": item["label"],
                "source_label": item["source_label"],
                "source_tier": item["source_tier"],
                "source_relpath": item["source_relpath"],
                "rerecorded_relpath": item["rerecorded_relpath"],
                "group_id": item["group_id"],
                "split": split,
                "cv_fold": str(fold),
                "source_sha256": item["digest"],
                "rerecorded_sha256": item["rerecorded_digest"],
                "source_sample_rate_hz": str(item["sample_rate_hz"]),
                "source_channels": str(item["channels"]),
            }
        )
    return assignment_rows


def write_package(
    writer: Writer,
    assignment_rows: list[dict[str, str]],
    exclusion_rows: list[dict[str, str]],
    background_rows: list[dict[str, str]],
    audit_counts: dict[str, int],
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
    assignments_path = writer.output_root / "split_assignments.csv"
    exclusions_path = writer.output_root / "excluded_sources.csv"
    background_manifest = writer.output_root / "background_manifest.csv"
    write_csv(manifest, MANIFEST_FIELDS, records)
    write_csv(assignments_path, ASSIGNMENT_FIELDS, assignment_rows)
    write_csv(exclusions_path, EXCLUSION_FIELDS, exclusion_rows)
    write_csv(background_manifest, BACKGROUND_FIELDS, background_rows)

    label_map_path = writer.output_root / "label_map.json"
    label_map_path.write_text(
        json.dumps({"labels": TYPE_LABELS, "label_to_index": TYPE_TO_INDEX}, indent=2)
        + "\n",
        encoding="utf-8",
    )

    parent_counts = Counter(
        (row["split"], row["source_tier"], row["label"])
        for row in assignment_rows
    )
    split_counts = Counter(row["split"] for row in assignment_rows)
    class_counts = Counter(row["label"] for row in assignment_rows)
    variant_counts = Counter(
        (row["split"], row["variant_id"], row["label"])
        for row in records
        if int(row["view_index"]) == 0
    )
    background_counts = Counter(row["source_name"] for row in background_rows)
    summary: dict[str, object] = {
        "schema_version": 3,
        "package_name": PACKAGE_NAME,
        "seed": seed,
        "sample_rate_hz": TARGET_SAMPLE_RATE,
        "view_duration_s": VIEW_SECONDS,
        "labels": TYPE_LABELS,
        "source_recordings": len(assignment_rows),
        "tier1_originals": sum(row["source_tier"] == "tier1" for row in assignment_rows),
        "tier1_target_mic_rerecordings": sum(
            row["source_tier"] == "tier1" for row in assignment_rows
        ),
        "tier2_unique_novel_originals": sum(
            row["source_tier"] == "tier2" for row in assignment_rows
        ),
        "bags": len({row["bag_id"] for row in records}),
        "manifest_rows": len(records),
        "split_ratios": SPLIT_RATIOS,
        "split_source_counts": dict(sorted(split_counts.items())),
        "class_source_counts": dict(sorted(class_counts.items())),
        "parent_counts": {
            f"{split}:{tier}:{label}": count
            for (split, tier, label), count in sorted(parent_counts.items())
        },
        "variant_counts": {
            f"{split}:{variant}:{label}": count
            for (split, variant, label), count in sorted(variant_counts.items())
        },
        "source_audit": audit_counts,
        "background_files": len(background_rows),
        "background_counts": dict(sorted(background_counts.items())),
        "augmentation_policy": (
            "No augmented cry files are stored. Background mixing and all other "
            "waveform/spectrogram transforms run only in the training loader."
        ),
    }
    summary_path = writer.output_root / "build_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    card = writer.output_root / "DATASET_CARD.md"
    card.write_text(
        "# InfantCry-DBL Tier 1 + Tier 2 cry-type dataset V3\n\n"
        "This package treats both InfantCry-DBL tiers as usable five-class Dunstan "
        "pattern supervision. It contains 334 non-conflicting Tier 1 originals, "
        "their 334 target-microphone rerecordings, and 1,015 novel unique Tier 2 "
        "originals. No other cry-type dataset is included.\n\n"
        "The fixed seed-42 split is stratified by label and tier at approximately "
        "70/15/15. Tier 1 original/rerecorded pairs and exact duplicate families "
        "always share one split. Tier 2 files already present in Tier 1 and repeated "
        "Tier 2 copies are removed. Three exact-audio groups with contradictory labels "
        "are quarantined in `excluded_sources.csv`.\n\n"
        "Validation and test recordings are never augmented. The training loader "
        "keeps the V2 gain, shift, speed, Gaussian-noise, polarity, SpecAugment, and "
        "target-microphone UrbanSound8K/ESC-50 background-mixing policy.\n\n"
        "The five outputs are informational acoustic-pattern guidance. They are not "
        "verified physiological causes or clinical diagnoses. Tier 2 source provenance "
        "remains unconfirmed even though this experiment assumes its labels are usable.\n",
        encoding="utf-8",
    )

    checksum_targets = [
        manifest,
        assignments_path,
        exclusions_path,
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
        default=project / "generated" / PACKAGE_NAME,
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    for required in (args.dbl_root, args.rerecorded_root, args.background_root):
        if not required.is_dir():
            raise FileNotFoundError(f"Missing input directory: {required}")
    if args.output_root.exists():
        raise FileExistsError(
            "Output already exists; choose a new directory or remove it explicitly: "
            f"{args.output_root}"
        )

    writer = Writer(args.output_root)
    source_root, items, exclusion_rows, audit_counts = load_items(
        args.dbl_root,
        args.rerecorded_root,
    )
    assignments = assign_splits(items, args.seed)
    assignment_rows = add_sources(
        writer,
        source_root,
        args.rerecorded_root,
        items,
        assignments,
    )
    background_rows = add_backgrounds(args.output_root, args.background_root)
    summary = write_package(
        writer,
        assignment_rows,
        exclusion_rows,
        background_rows,
        audit_counts,
        args.seed,
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
