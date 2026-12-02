#!/usr/bin/env python3
"""Build the leakage-aware, 16 kHz, five-second YAMNet E1 dataset.

The generated dataset contains:

* Donate-a-Cry originals and target-microphone rerecordings with five grouped folds;
* deduplicated InfantCry-DBL audio as training-only binary cry supervision;
* an explicitly quarantined DBL type label column for a research-only ablation;
* a bounded, group-aware selection of ICSD, target-microphone, ESC-50 and
  UrbanSound8K binary examples from the already-built ESP32 v3 manifest.

All generated WAV files are mono, 16 kHz, PCM16, and exactly five seconds long.
Long weakly labelled recordings receive start/end views so the preparation does not
guess a single cry location. Every derivative remains bound to its parent/group.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.model_selection import StratifiedGroupKFold

from audit_infantcry_dbl import (
    DBL_TO_TYPE,
    actual_path_for_row,
    locate_dataset_root,
    sha256,
)


TYPE_LABELS = ["belly_pain", "burping", "discomfort", "hungry", "tired"]
TYPE_TO_INDEX = {label: index for index, label in enumerate(TYPE_LABELS)}
TARGET_SAMPLE_RATE = 16_000
VIEW_DURATION_S = 5.0
VIEW_SAMPLES = int(TARGET_SAMPLE_RATE * VIEW_DURATION_S)
# Drop only effectively digital-silent auxiliary windows. These add no useful
# evidence and identical zero-filled tails can otherwise occur in every fixed split.
BINARY_MIN_RMS = 1e-5

DONATE_CLASS_TO_TYPE = {
    "belly_pain": "belly_pain",
    "burping": "burping",
    "discomfort": "discomfort",
    "hungry": "hungry",
    "tired": "tired",
}

# Caps apply after collapsing the ESP32 v3 window manifest to one view per source
# group. Hard-negative windows are selected before ordinary windows.
BINARY_GROUP_CAPS = {
    ("train", "non_cry"): 400,
    ("val", "non_cry"): 150,
    ("test", "non_cry"): 150,
    ("train", "cry"): 800,
    ("val", "cry"): 300,
    ("test", "cry"): 300,
}


MANIFEST_FIELDS = [
    "example_id",
    "audio_path",
    "parent_id",
    "variant_id",
    "group_id",
    "source_dataset",
    "source_tier",
    "source_partition",
    "source_relpath",
    "source_label",
    "cry_label",
    "type_label",
    "type_index",
    "type_supervision_default",
    "type_supervision_research",
    "type_label_status",
    "cv_fold",
    "fixed_split",
    "view_index",
    "view_start_s",
    "view_valid_duration_s",
    "source_duration_s",
    "is_derivative",
    "evaluation_eligible",
    "hard_negative",
    "mining_score",
    "parent_view_weight",
    "license_status",
    "provenance_status",
    "source_sha256",
    "prepared_sha256",
]


def stable_id(*parts: object, length: int = 20) -> str:
    text = "\x1f".join(str(part) for part in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.size == 0:
        raise ValueError(f"Empty audio file: {path}")
    mono = np.mean(audio, axis=1, dtype=np.float32)
    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    if sample_rate != TARGET_SAMPLE_RATE:
        divisor = math.gcd(sample_rate, TARGET_SAMPLE_RATE)
        mono = resample_poly(
            mono,
            TARGET_SAMPLE_RATE // divisor,
            sample_rate // divisor,
        ).astype(np.float32, copy=False)
    return mono, TARGET_SAMPLE_RATE


def render_view(
    source_audio: np.ndarray,
    requested_start_s: float,
) -> tuple[np.ndarray, float, float]:
    source_duration_s = len(source_audio) / TARGET_SAMPLE_RATE
    max_start_s = max(0.0, source_duration_s - VIEW_DURATION_S)
    start_s = min(max(0.0, requested_start_s), max_start_s)
    start_sample = int(round(start_s * TARGET_SAMPLE_RATE))
    segment = source_audio[start_sample : start_sample + VIEW_SAMPLES].copy()
    valid_duration_s = min(VIEW_DURATION_S, len(segment) / TARGET_SAMPLE_RATE)

    if segment.size:
        segment -= float(np.mean(segment))
    segment = np.clip(segment, -1.0, 1.0)
    if len(segment) < VIEW_SAMPLES:
        padded = np.zeros(VIEW_SAMPLES, dtype=np.float32)
        offset = (VIEW_SAMPLES - len(segment)) // 2
        padded[offset : offset + len(segment)] = segment
        segment = padded
    return segment, start_s, valid_duration_s


def weak_bag_view_starts(duration_s: float) -> list[float]:
    max_start = max(0.0, duration_s - VIEW_DURATION_S)
    if max_start < 0.25:
        return [0.0]
    return [0.0, max_start]


class DatasetWriter:
    def __init__(self, output_root: Path):
        self.output_root = output_root
        self.audio_root = output_root / "audio"
        self.audio_root.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []
        self._source_hash_cache: dict[Path, str] = {}
        self.generated_files = 0

    def source_hash(self, path: Path) -> str:
        resolved = path.resolve()
        if resolved not in self._source_hash_cache:
            self._source_hash_cache[resolved] = sha256(path)
        return self._source_hash_cache[resolved]

    def add_view(
        self,
        *,
        source_path: Path,
        requested_start_s: float,
        source_dataset: str,
        source_tier: str,
        source_partition: str,
        source_relpath: str,
        source_label: str,
        parent_id: str,
        variant_id: str,
        group_id: str,
        cry_label: int,
        type_label: str,
        type_supervision_default: int,
        type_supervision_research: int,
        type_label_status: str,
        cv_fold: int,
        fixed_split: str,
        view_index: int,
        is_derivative: int,
        evaluation_eligible: int,
        hard_negative: int = 0,
        mining_score: str = "",
        license_status: str,
        provenance_status: str,
    ) -> None:
        source_audio, _ = read_audio(source_path)
        source_duration_s = len(source_audio) / TARGET_SAMPLE_RATE
        view, actual_start_s, valid_duration_s = render_view(
            source_audio, requested_start_s
        )
        source_digest = self.source_hash(source_path)
        example_id = stable_id(
            source_dataset,
            source_digest,
            parent_id,
            variant_id,
            round(actual_start_s, 6),
        )
        relative_audio = Path("audio") / source_dataset / f"{example_id}.wav"
        output_path = self.output_root / relative_audio
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not output_path.is_file():
            sf.write(
                output_path,
                view,
                TARGET_SAMPLE_RATE,
                subtype="PCM_16",
                format="WAV",
            )
            self.generated_files += 1
            if self.generated_files % 250 == 0:
                print(f"Prepared {self.generated_files} audio views...", flush=True)

        self.records.append(
            {
                "example_id": example_id,
                "audio_path": relative_audio.as_posix(),
                "parent_id": parent_id,
                "variant_id": variant_id,
                "group_id": group_id,
                "source_dataset": source_dataset,
                "source_tier": source_tier,
                "source_partition": source_partition,
                "source_relpath": source_relpath,
                "source_label": source_label,
                "cry_label": cry_label,
                "type_label": type_label,
                "type_index": TYPE_TO_INDEX[type_label] if type_label else -1,
                "type_supervision_default": type_supervision_default,
                "type_supervision_research": type_supervision_research,
                "type_label_status": type_label_status,
                "cv_fold": cv_fold,
                "fixed_split": fixed_split,
                "view_index": view_index,
                "view_start_s": round(actual_start_s, 6),
                "view_valid_duration_s": round(valid_duration_s, 6),
                "source_duration_s": round(source_duration_s, 6),
                "is_derivative": is_derivative,
                "evaluation_eligible": evaluation_eligible,
                "hard_negative": hard_negative,
                "mining_score": mining_score,
                "parent_view_weight": 1.0,
                "license_status": license_status,
                "provenance_status": provenance_status,
                "source_sha256": source_digest,
                "prepared_sha256": sha256(output_path),
            }
        )

    def normalize_parent_weights(self) -> None:
        indices_by_parent: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
        for index, record in enumerate(self.records):
            indices_by_parent[
                (str(record["source_dataset"]), str(record["parent_id"]))
            ].append(index)
        for indices in indices_by_parent.values():
            weight = 1.0 / len(indices)
            for index in indices:
                self.records[index]["parent_view_weight"] = round(weight, 8)


def donate_group_folds(original_files: list[Path], seed: int) -> dict[str, int]:
    labels = [DONATE_CLASS_TO_TYPE[path.parent.name] for path in original_files]
    groups = [path.stem[:36].lower() for path in original_files]
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed,
    )
    group_to_fold: dict[str, int] = {}
    for fold, (_, validation_indices) in enumerate(
        splitter.split(original_files, labels, groups)
    ):
        for index in validation_indices:
            group = groups[index]
            previous = group_to_fold.setdefault(group, fold)
            if previous != fold:
                raise AssertionError(f"Group assigned to multiple folds: {group}")
    if len(group_to_fold) != len(set(groups)):
        raise AssertionError("Not every Donate-a-Cry group received a fold")
    return group_to_fold


def add_donateacry(
    writer: DatasetWriter,
    original_root: Path,
    rerecorded_root: Path,
    seed: int,
) -> dict[str, Any]:
    originals = sorted(original_root.rglob("*.wav"))
    group_to_fold = donate_group_folds(originals, seed)
    missing_rerecordings: list[str] = []

    for original in originals:
        type_label = DONATE_CLASS_TO_TYPE[original.parent.name]
        app_uuid = original.stem[:36].lower()
        parent_id = f"donate:{original.stem.lower()}"
        variants = [("original", original, 0)]
        rerecorded = (
            rerecorded_root
            / original.parent.name
            / f"{original.stem}_rerecorded.wav"
        )
        if rerecorded.is_file():
            variants.append(("target_mic_rerecorded", rerecorded, 1))
        else:
            missing_rerecordings.append(original.relative_to(original_root).as_posix())

        for variant_id, source_path, is_derivative in variants:
            source_audio, _ = read_audio(source_path)
            duration_s = len(source_audio) / TARGET_SAMPLE_RATE
            starts = weak_bag_view_starts(duration_s)
            for view_index, start_s in enumerate(starts):
                writer.add_view(
                    source_path=source_path,
                    requested_start_s=start_s,
                    source_dataset="donateacry",
                    source_tier="cleaned_five_class",
                    source_partition="grouped_five_fold_cv",
                    source_relpath=source_path.name,
                    source_label=original.parent.name,
                    parent_id=parent_id,
                    variant_id=variant_id,
                    group_id=f"donate:{app_uuid}",
                    cry_label=1,
                    type_label=type_label,
                    type_supervision_default=1,
                    type_supervision_research=1,
                    type_label_status="weak_contributor_suspected_reason",
                    cv_fold=group_to_fold[app_uuid],
                    fixed_split="cv",
                    view_index=view_index,
                    is_derivative=is_derivative,
                    evaluation_eligible=1,
                    license_status="ODbL_1.0_and_Database_Contents_License",
                    provenance_status="source_repository_and_parent_pair_verified",
                )

    return {
        "source_recordings": len(originals),
        "app_instance_groups": len(group_to_fold),
        "missing_rerecordings": missing_rerecordings,
    }


def add_infantcry_dbl(
    writer: DatasetWriter,
    dbl_root: Path,
    donate_root: Path,
) -> dict[str, Any]:
    root = locate_dataset_root(dbl_root)
    with (root / "metadata.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    row_by_path = {
        actual_path_for_row(root, row).resolve(): row
        for row in rows
        if actual_path_for_row(root, row).is_file()
    }

    paths_by_hash: defaultdict[str, list[Path]] = defaultdict(list)
    for path in sorted(root.rglob("*.wav")):
        paths_by_hash[sha256(path)].append(path)
    donate_hashes = {sha256(path) for path in donate_root.rglob("*.wav")}

    skipped_donate_overlap = 0
    conflicting_groups = 0
    research_type_rows = 0
    binary_only_rows = 0
    canonical_files = 0

    for digest, paths in sorted(paths_by_hash.items()):
        if digest in donate_hashes:
            skipped_donate_overlap += len(paths)
            continue
        metadata = [row_by_path[path.resolve()] for path in paths]
        labels = {row["class"] for row in metadata}
        conflict = len(labels) > 1
        if conflict:
            conflicting_groups += 1

        # Prefer the declared Tier-1 source when identical bytes occur across tiers;
        # otherwise choose deterministically. The group remains training-only.
        canonical = min(
            paths,
            key=lambda path: (
                0 if row_by_path[path.resolve()]["tier"] == "1" else 1,
                path.as_posix(),
            ),
        )
        row = row_by_path[canonical.resolve()]
        type_label = DBL_TO_TYPE[row["class"]]
        research_mask = 0 if conflict else 1
        canonical_files += 1
        research_type_rows += research_mask
        binary_only_rows += 1 - research_mask

        source_audio, _ = read_audio(canonical)
        duration_s = len(source_audio) / TARGET_SAMPLE_RATE
        for view_index, start_s in enumerate(weak_bag_view_starts(duration_s)):
            writer.add_view(
                source_path=canonical,
                requested_start_s=start_s,
                source_dataset="infantcry_dbl",
                source_tier=row["tier"],
                source_partition="auxiliary_train_only",
                source_relpath=canonical.relative_to(root).as_posix(),
                source_label=row["class"],
                parent_id=f"dbl:sha256:{digest}",
                variant_id="canonical_exact_hash",
                group_id=f"dbl:sha256:{digest}",
                cry_label=1,
                type_label=type_label,
                type_supervision_default=0,
                type_supervision_research=research_mask,
                type_label_status=(
                    "quarantined_exact_duplicate_label_conflict"
                    if conflict
                    else "quarantined_unconfirmed_provenance_and_infant_identity"
                ),
                cv_fold=-1,
                fixed_split="aux_train",
                view_index=view_index,
                is_derivative=0,
                evaluation_eligible=0,
                license_status=(
                    "deposit_CC_BY_4.0_underlying_source_rights_require_review"
                ),
                provenance_status=(
                    "tier1_source_declared" if row["tier"] == "1" else "unconfirmed"
                ),
            )

    return {
        "archive_rows": len(rows),
        "unique_exact_hashes": len(paths_by_hash),
        "canonical_files_after_donate_overlap_removal": canonical_files,
        "skipped_files_overlapping_donateacry": skipped_donate_overlap,
        "conflicting_hash_groups_binary_only": conflicting_groups,
        "research_only_type_parents": research_type_rows,
        "binary_only_parents": binary_only_rows,
        "default_type_supervision": False,
    }


def numeric_score(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("-inf")


def select_binary_groups(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: defaultdict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["source_name"].startswith("donateacry"):
            continue
        key = (row["split"], row["label"], row["source_name"], row["group_id"])
        grouped[key].append(row)

    representatives: defaultdict[
        tuple[str, str, str], list[dict[str, str]]
    ] = defaultdict(list)
    for (split, label, source_name, _), group_rows in grouped.items():
        representative = max(
            group_rows,
            key=lambda row: (
                row.get("hard_negative", "False") == "True",
                numeric_score(row.get("mining_score", "")),
                row["filepath"],
            ),
        )
        representatives[(split, label, source_name)].append(representative)

    selected: list[dict[str, str]] = []
    for (split, label, source_name), candidates in sorted(representatives.items()):
        cap = BINARY_GROUP_CAPS[(split, label)]
        candidates.sort(
            key=lambda row: (
                -(row.get("hard_negative", "False") == "True"),
                -numeric_score(row.get("mining_score", "")),
                stable_id(row["group_id"], source_name, split),
            )
        )
        selected.extend(candidates[:cap])
    return selected


def license_for_binary_source(source_name: str) -> str:
    if source_name.startswith("icsd"):
        return "ICSD_source_audio_copyright_review_required"
    if source_name == "esc50":
        return "ESC50_CC_BY_NC_3.0"
    if source_name == "urbansound8k":
        return "UrbanSound8K_CC_BY_NC_3.0"
    if source_name == "target_mic_rerecorded_noncry":
        return "inherits_source_license_private_research_copy"
    return "source_license_review_required"


def add_binary_auxiliary(
    writer: DatasetWriter,
    esp_manifest: Path,
) -> dict[str, Any]:
    with esp_manifest.open(newline="", encoding="utf-8") as handle:
        all_rows = list(csv.DictReader(handle))
    selected = select_binary_groups(all_rows)
    skipped_missing: list[str] = []
    skipped_low_energy: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    esp_dataset_root = esp_manifest.parent.parent

    for row in selected:
        # Preserve the strong one-second window selected by the ESP32 v3 builder.
        # Expanding its original recording to five seconds can cross an event boundary
        # and silently turn a no-cry label into a cry-containing example. The prepared
        # view center-pads this verified window; the embedding cache later removes the
        # padding and supplies a temporal mask to the head.
        source_path = esp_dataset_root / row["filepath"]
        if not source_path.is_file():
            skipped_missing.append(source_path.as_posix())
            continue
        source_audio, _ = read_audio(source_path)
        rms = float(np.sqrt(np.mean(np.square(source_audio, dtype=np.float64))))
        if rms < BINARY_MIN_RMS:
            skipped_low_energy[f"{row['split']}:{row['source_name']}"] += 1
            continue
        split = row["split"]
        label = row["label"]
        cry_label = 1 if label == "cry" else 0
        counts[f"{split}:{label}:{row['source_name']}"] += 1
        writer.add_view(
            source_path=source_path,
            requested_start_s=0.0,
            source_dataset="binary_auxiliary",
            source_tier=row["source_name"],
            source_partition=row["source_partition"],
            source_relpath=row["filepath"],
            source_label=label,
            parent_id=(
                f"binary:{row['source_name']}:{label}:{row['group_id']}"
            ),
            variant_id=row["source_name"],
            group_id=row["group_id"],
            cry_label=cry_label,
            type_label="",
            type_supervision_default=0,
            type_supervision_research=0,
            type_label_status="not_available",
            cv_fold=-1,
            fixed_split=f"binary_{split}",
            view_index=0,
            is_derivative=1,
            evaluation_eligible=1 if split in {"val", "test"} else 0,
            hard_negative=1 if row.get("hard_negative") == "True" else 0,
            mining_score=row.get("mining_score", ""),
            license_status=license_for_binary_source(row["source_name"]),
            provenance_status="inherited_from_esp32_v3_grouped_manifest",
        )

    return {
        "selected_groups": len(selected),
        "prepared_groups": sum(counts.values()),
        "counts": dict(sorted(counts.items())),
        "missing_original_paths": skipped_missing,
        "low_energy_rms_threshold": BINARY_MIN_RMS,
        "skipped_low_energy": dict(sorted(skipped_low_energy.items())),
    }


def write_manifest(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(records)


def manifest_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(
        (
            str(record["fixed_split"]),
            str(record["source_dataset"]),
            str(record["cry_label"]),
            str(record["type_label"]),
        )
        for record in records
    )
    fold_type_parent_counts: dict[str, dict[str, int]] = {}
    for fold in range(5):
        parents = {
            (str(record["parent_id"]), str(record["type_label"]))
            for record in records
            if record["source_dataset"] == "donateacry"
            and int(record["cv_fold"]) == fold
        }
        fold_type_parent_counts[str(fold)] = dict(
            sorted(Counter(label for _, label in parents).items())
        )

    return {
        "manifest_rows": len(records),
        "unique_audio_views": len({record["audio_path"] for record in records}),
        "unique_parents": len(
            {(record["source_dataset"], record["parent_id"]) for record in records}
        ),
        "default_type_supervision_rows": sum(
            int(record["type_supervision_default"]) for record in records
        ),
        "research_type_supervision_rows": sum(
            int(record["type_supervision_research"]) for record in records
        ),
        "counts": {
            "|".join(key): value for key, value in sorted(counts.items())
        },
        "donate_validation_parent_counts_by_fold": fold_type_parent_counts,
    }


def write_dataset_card(output_root: Path, summary: dict[str, Any]) -> None:
    text = f"""# YAMNet E1 Prepared Dataset

This generated package contains {summary['manifest_rows']} five-second, mono,
16 kHz PCM16 views. It is intended for the Raspberry Pi shared-encoder E1 baseline.

## Supervision policy

- Donate-a-Cry supplies the default five-way type labels and uses five grouped folds
  based on app-instance UUID.
- Original and target-microphone variants, start/end views, and all derivatives share
  a parent and fold. `parent_view_weight` makes each parent contribute total weight 1.
- InfantCry-DBL is deduplicated and training-only. Its type labels are disabled by
  default because the local audit found cross-tier duplicates, exact label conflicts,
  unconfirmed Tier-2 provenance, and Donate-a-Cry hungry files relabelled as burping.
- The DBL `type_supervision_research` column exists only for the explicitly named
  research-only ablation. DBL rows are never valid validation/test evidence.
- ICSD and environmental data supervise only the binary cry head.

## Split interpretation

- `fixed_split=cv`: use `cv_fold` as the held-out Donate-a-Cry validation fold.
- `fixed_split=aux_train`: training only, never evaluation.
- `fixed_split=binary_train|binary_val|binary_test`: fixed grouped binary partitions
  inherited from the ESP32 v3 dataset.

The Donate-a-Cry UUID identifies an app installation, not a verified infant. Even the
five-fold results are research estimates and cannot replace infant-disjoint external
validation.

## Labels

`belly_pain`, `burping`, `discomfort`, `hungry`, `tired` map to indices 0-4 in
`label_map.json`. These are caregiver-reported or DBL acoustic categories, not medical
diagnoses.
"""
    (output_root / "DATASET_CARD.md").write_text(text, encoding="utf-8")


def build(args: argparse.Namespace, *, donate_only: bool = False) -> dict[str, Any]:
    output_root: Path = args.output_root
    if (output_root / "manifest.csv").exists():
        raise FileExistsError(
            f"{output_root} already contains manifest.csv; choose a new output path"
        )
    output_root.mkdir(parents=True, exist_ok=True)
    writer = DatasetWriter(output_root)

    donate = add_donateacry(
        writer,
        args.donate_root,
        args.donate_rerecorded_root,
        args.seed,
    )
    if donate_only:
        writer.normalize_parent_weights()
        write_manifest(output_root / "manifest.csv", writer.records)
        return donate

    dbl = add_infantcry_dbl(writer, args.dbl_root, args.donate_root)
    binary = add_binary_auxiliary(writer, args.esp_manifest)
    writer.normalize_parent_weights()
    writer.records.sort(
        key=lambda record: (
            str(record["fixed_split"]),
            str(record["source_dataset"]),
            str(record["group_id"]),
            str(record["example_id"]),
        )
    )

    write_manifest(output_root / "manifest.csv", writer.records)
    label_map = {
        "type_labels": TYPE_LABELS,
        "type_to_index": TYPE_TO_INDEX,
        "cry_labels": {"non_cry": 0, "cry": 1},
    }
    (output_root / "label_map.json").write_text(
        json.dumps(label_map, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = manifest_summary(writer.records)
    build_summary = {
        "version": "yamnet_e1_prepared_v1",
        "seed": args.seed,
        "target_sample_rate_hz": TARGET_SAMPLE_RATE,
        "view_duration_s": VIEW_DURATION_S,
        "donateacry": donate,
        "infantcry_dbl": dbl,
        "binary_auxiliary": binary,
        "manifest": summary,
    }
    (output_root / "build_summary.json").write_text(
        json.dumps(build_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_dataset_card(output_root, summary)

    checksum_lines = []
    for path in sorted(output_root.rglob("*")):
        if path.is_file() and path.name != "checksums.sha256":
            checksum_lines.append(
                f"{sha256(path)}  {path.relative_to(output_root).as_posix()}"
            )
    (output_root / "checksums.sha256").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8"
    )
    return build_summary


def default_paths() -> dict[str, Path]:
    model_dir = Path(__file__).resolve().parent
    datasets = model_dir.parent / "datasets"
    return {
        "donate_root": datasets
        / "donateacry-corpus"
        / "donateacry_corpus_cleaned_and_updated_data",
        "donate_rerecorded_root": datasets
        / "donateacry-corpus-rerecorded-mic"
        / "donateacry_corpus_cleaned_and_updated_data",
        "dbl_root": datasets / "infantcry-dbl-v1",
        "esp_manifest": datasets
        / "esp32_trigger_dataset_fixed_v3_hard_negatives"
        / "manifests"
        / "manifest.csv",
        "output_root": model_dir / "generated" / "yamnet_e1_prepared_v1",
    }


def main() -> None:
    defaults = default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donate-root", type=Path, default=defaults["donate_root"])
    parser.add_argument(
        "--donate-rerecorded-root",
        type=Path,
        default=defaults["donate_rerecorded_root"],
    )
    parser.add_argument("--dbl-root", type=Path, default=defaults["dbl_root"])
    parser.add_argument("--esp-manifest", type=Path, default=defaults["esp_manifest"])
    parser.add_argument(
        "--donate-only", action="store_true",
        help="Prepare only the Donate-a-Cry inputs for the receiver detector.",
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_root is None:
        args.output_root = defaults["output_root"]
        if args.donate_only:
            args.output_root = args.output_root.with_name("donateacry_prepared")

    summary = build(args, donate_only=args.donate_only)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
