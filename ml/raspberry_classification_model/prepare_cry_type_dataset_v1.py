#!/usr/bin/env python3
"""Build the merged five-class cry-type dataset used by the Raspberry classifier.

The detector dataset and detector artifacts are intentionally not read or modified.
This builder accepts the source labels from Donate-a-Cry, InfantCry-DBL,
EnesBabyCries1, and Infant's Cry Sound, while still removing exact duplicate
contradictions and keeping related recordings in one split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.model_selection import StratifiedGroupKFold

from audit_infantcry_dbl import DBL_TO_TYPE, actual_path_for_row, locate_dataset_root


TYPE_LABELS = ["belly_pain", "burping", "discomfort", "hungry", "tired"]
TYPE_TO_INDEX = {label: index for index, label in enumerate(TYPE_LABELS)}
TARGET_SAMPLE_RATE = 16_000
VIEW_SECONDS = 5.0
VIEW_SAMPLES = int(TARGET_SAMPLE_RATE * VIEW_SECONDS)
MAX_VIEWS = 3
SEED = 42

MANIFEST_FIELDS = [
    "example_id",
    "audio_path",
    "bag_id",
    "parent_id",
    "variant_id",
    "group_id",
    "source_name",
    "source_tier",
    "source_relpath",
    "source_label",
    "label",
    "label_index",
    "split",
    "cv_fold",
    "view_index",
    "view_start_s",
    "valid_duration_s",
    "source_duration_s",
    "is_derivative",
    "evaluation_eligible",
    "bag_weight",
    "license",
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


def stable_id(*parts: object, length: int = 20) -> str:
    payload = "\x1f".join(map(str, parts)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:length]


def decode_with_external_tool(path: Path) -> tuple[np.ndarray, int]:
    """Decode formats unsupported by libsndfile without changing global Python."""
    with tempfile.TemporaryDirectory(prefix="cry_type_decode_") as directory:
        output = Path(directory) / "decoded.wav"
        ffmpeg = shutil.which("ffmpeg")
        afconvert = shutil.which("afconvert")
        if ffmpeg:
            command = [
                ffmpeg,
                "-v",
                "error",
                "-y",
                "-i",
                str(path),
                "-ac",
                "1",
                "-ar",
                str(TARGET_SAMPLE_RATE),
                str(output),
            ]
        elif afconvert:
            command = [
                afconvert,
                str(path),
                str(output),
                "-f",
                "WAVE",
                "-d",
                f"LEI16@{TARGET_SAMPLE_RATE}",
                "-c",
                "1",
            ]
        else:
            raise RuntimeError(
                f"Cannot decode {path.suffix}: install ffmpeg (or run on macOS "
                "with afconvert) before building the local upload dataset"
            )
        subprocess.run(command, check=True, capture_output=True)
        return sf.read(output, dtype="float32", always_2d=True)


def read_audio(path: Path) -> np.ndarray:
    try:
        audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    except (RuntimeError, sf.LibsndfileError):
        audio, sample_rate = decode_with_external_tool(path)
    if audio.size == 0:
        raise ValueError(f"Empty audio file: {path}")
    mono = np.mean(audio, axis=1, dtype=np.float32)
    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    if sample_rate != TARGET_SAMPLE_RATE:
        divisor = math.gcd(int(sample_rate), TARGET_SAMPLE_RATE)
        mono = resample_poly(
            mono,
            TARGET_SAMPLE_RATE // divisor,
            int(sample_rate) // divisor,
        ).astype(np.float32, copy=False)
    if mono.size:
        mono -= float(np.mean(mono))
    return np.clip(mono, -1.0, 1.0)


def view_starts(duration_s: float) -> list[float]:
    maximum = max(0.0, duration_s - VIEW_SECONDS)
    if maximum < 0.25:
        return [0.0]
    count = min(MAX_VIEWS, max(2, math.ceil(duration_s / VIEW_SECONDS)))
    return sorted(set(np.linspace(0.0, maximum, count).round(6).tolist()))


def render_view(audio: np.ndarray, start_s: float) -> tuple[np.ndarray, float]:
    start = int(round(start_s * TARGET_SAMPLE_RATE))
    segment = audio[start : start + VIEW_SAMPLES].copy()
    valid_duration = len(segment) / TARGET_SAMPLE_RATE
    if len(segment) < VIEW_SAMPLES:
        padded = np.zeros(VIEW_SAMPLES, dtype=np.float32)
        offset = (VIEW_SAMPLES - len(segment)) // 2
        padded[offset : offset + len(segment)] = segment
        segment = padded
    return segment, valid_duration


def split_for_fold(fold: int) -> str:
    return "test" if fold == 0 else "val" if fold == 1 else "train"


def grouped_folds(items: list[dict[str, str]], seed: int) -> dict[str, int]:
    """Assign five deterministic folds while keeping every group intact."""
    groups = np.asarray([item["group_id"] for item in items])
    labels = np.asarray([TYPE_TO_INDEX[item["label"]] for item in items])
    unique_groups = sorted(set(groups.tolist()))
    if len(unique_groups) < 5:
        raise ValueError("At least five groups are required for grouped splitting")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    mapping: dict[str, int] = {}
    placeholder = np.zeros(len(items), dtype=np.uint8)
    for fold, (_, held_out) in enumerate(splitter.split(placeholder, labels, groups)):
        for group in groups[held_out]:
            previous = mapping.setdefault(str(group), fold)
            if previous != fold:
                raise AssertionError(f"Group assigned to multiple folds: {group}")
    if set(mapping) != set(unique_groups):
        raise AssertionError("Not every group received a fold")
    return mapping


class Writer:
    def __init__(self, output_root: Path):
        self.output_root = output_root
        self.audio_root = output_root / "audio"
        self.audio_root.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []
        self.source_hash_cache: dict[Path, str] = {}

    def source_hash(self, path: Path) -> str:
        resolved = path.resolve()
        if resolved not in self.source_hash_cache:
            self.source_hash_cache[resolved] = sha256(path)
        return self.source_hash_cache[resolved]

    def add_source(
        self,
        *,
        source_path: Path,
        source_name: str,
        source_tier: str,
        source_root: Path,
        source_label: str,
        label: str,
        parent_id: str,
        variant_id: str,
        group_id: str,
        split: str,
        fold: int,
        derivative: bool,
        evaluation_eligible: bool,
        bag_weight: float,
        license_name: str,
        provenance_status: str,
    ) -> int:
        audio = read_audio(source_path)
        duration = len(audio) / TARGET_SAMPLE_RATE
        bag_id = f"bag_{stable_id(source_name, parent_id, variant_id)}"
        digest = self.source_hash(source_path)
        starts = view_starts(duration)
        for view_index, start_s in enumerate(starts):
            waveform, valid_duration = render_view(audio, start_s)
            example_id = f"type_{stable_id(bag_id, view_index, start_s)}"
            relative = Path("audio") / split / label / f"{example_id}.wav"
            destination = self.output_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            sf.write(destination, waveform, TARGET_SAMPLE_RATE, subtype="PCM_16")
            self.records.append(
                {
                    "example_id": example_id,
                    "audio_path": relative.as_posix(),
                    "bag_id": bag_id,
                    "parent_id": parent_id,
                    "variant_id": variant_id,
                    "group_id": group_id,
                    "source_name": source_name,
                    "source_tier": source_tier,
                    "source_relpath": source_path.relative_to(source_root).as_posix(),
                    "source_label": source_label,
                    "label": label,
                    "label_index": TYPE_TO_INDEX[label],
                    "split": split,
                    "cv_fold": fold,
                    "view_index": view_index,
                    "view_start_s": f"{start_s:.6f}",
                    "valid_duration_s": f"{valid_duration:.6f}",
                    "source_duration_s": f"{duration:.6f}",
                    "is_derivative": int(derivative),
                    "evaluation_eligible": int(evaluation_eligible),
                    "bag_weight": f"{bag_weight:.6f}",
                    "license": license_name,
                    "provenance_status": provenance_status,
                    "source_sha256": digest,
                    "prepared_sha256": sha256(destination),
                }
            )
        return len(starts)


def donate_items(original_root: Path) -> list[dict[str, str]]:
    return [
        {
            "path": str(path),
            "group_id": f"donate:{path.stem[:36].lower()}",
            "label": path.parent.name,
        }
        for path in sorted(original_root.rglob("*.wav"))
        if path.parent.name in TYPE_TO_INDEX
    ]


def add_donate(
    writer: Writer,
    original_root: Path,
    rerecorded_root: Path,
    seed: int,
) -> dict[str, Any]:
    items = donate_items(original_root)
    folds = grouped_folds(items, seed)
    missing_rerecorded: list[str] = []
    bags = 0
    for item in items:
        original = Path(item["path"])
        label = item["label"]
        group_id = item["group_id"]
        fold = folds[group_id]
        split = split_for_fold(fold)
        parent_id = f"donate:{original.stem.lower()}"
        variants = [("original", original, original_root, False, 1.0)]
        rerecorded = rerecorded_root / label / f"{original.stem}_rerecorded.wav"
        if rerecorded.is_file():
            variants.append(
                ("target_mic_rerecorded", rerecorded, rerecorded_root, True, 0.5)
            )
        else:
            missing_rerecorded.append(original.relative_to(original_root).as_posix())
        for variant, path, root, derivative, weight in variants:
            writer.add_source(
                source_path=path,
                source_name="donateacry",
                source_tier="cleaned_five_class",
                source_root=root,
                source_label=label,
                label=label,
                parent_id=parent_id,
                variant_id=variant,
                group_id=group_id,
                split=split,
                fold=fold,
                derivative=derivative,
                evaluation_eligible=True,
                bag_weight=weight,
                license_name="ODbL_1.0_and_Database_Contents_License",
                provenance_status="source_repository_label_accepted",
            )
            bags += 1
    return {
        "source_recordings": len(items),
        "bags_including_rerecordings": bags,
        "groups": len(folds),
        "missing_rerecordings": missing_rerecorded,
    }


def dbl_candidates(
    dbl_root: Path,
    donate_root: Path,
    mendeley_root: Path,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    root = locate_dataset_root(dbl_root)
    with (root / "metadata.csv").open(newline="", encoding="utf-8") as handle:
        metadata = list(csv.DictReader(handle))
    row_by_path = {
        actual_path_for_row(root, row).resolve(): row
        for row in metadata
        if actual_path_for_row(root, row).is_file()
    }
    donate_hashes = {sha256(path) for path in donate_root.rglob("*.wav")}
    mendeley_hashes = {
        sha256(path)
        for path in mendeley_root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".wav", ".m4a", ".3gp"}
    }
    paths_by_hash: defaultdict[str, list[Path]] = defaultdict(list)
    for path in sorted(root.rglob("*.wav")):
        paths_by_hash[sha256(path)].append(path)

    candidates: list[dict[str, str]] = []
    skipped_overlap = 0
    skipped_mendeley_overlap = 0
    skipped_conflicts = 0
    collapsed_duplicates = 0
    for digest, paths in sorted(paths_by_hash.items()):
        rows = [row_by_path[path.resolve()] for path in paths]
        labels = {DBL_TO_TYPE[row["class"]] for row in rows}
        if digest in donate_hashes:
            skipped_overlap += len(paths)
            continue
        if digest in mendeley_hashes:
            # The 2020 three-class deposit is the earlier, directly published
            # source for these exact bytes. Keep its original folder label and
            # prevent a copy from crossing into DBL validation/test.
            skipped_mendeley_overlap += len(paths)
            continue
        if len(labels) != 1:
            skipped_conflicts += len(paths)
            continue
        collapsed_duplicates += len(paths) - 1
        canonical = min(
            paths,
            key=lambda path: (
                0 if row_by_path[path.resolve()]["tier"] == "1" else 1,
                path.as_posix(),
            ),
        )
        row = row_by_path[canonical.resolve()]
        candidates.append(
            {
                "path": str(canonical),
                "root": str(root),
                "digest": digest,
                "label": next(iter(labels)),
                "source_label": row["class"],
                "source_tier": row["tier"],
                "clip_id": row["clip_id"],
                "group_id": f"dbl:clip:{row['clip_id']}",
                "provenance": (
                    "tier1_declared_source_label_accepted"
                    if row["tier"] == "1"
                    else "tier2_unconfirmed_source_label_accepted_for_experiment"
                ),
            }
        )
    return candidates, {
        "archive_files": sum(len(paths) for paths in paths_by_hash.values()),
        "unique_nonconflicting_nonoverlap_files": len(candidates),
        "skipped_donate_overlap_files": skipped_overlap,
        "skipped_mendeley_overlap_files": skipped_mendeley_overlap,
        "skipped_conflicting_label_files": skipped_conflicts,
        "collapsed_same_label_duplicate_files": collapsed_duplicates,
    }


def add_dbl(
    writer: Writer,
    dbl_root: Path,
    donate_root: Path,
    mendeley_root: Path,
    seed: int,
) -> dict[str, Any]:
    candidates, summary = dbl_candidates(dbl_root, donate_root, mendeley_root)
    folds = grouped_folds(candidates, seed + 1)
    for item in candidates:
        path = Path(item["path"])
        group_id = item["group_id"]
        fold = folds[group_id]
        writer.add_source(
            source_path=path,
            source_name="infantcry_dbl",
            source_tier=f"tier_{item['source_tier']}",
            source_root=Path(item["root"]),
            source_label=item["source_label"],
            label=item["label"],
            parent_id=f"dbl:sha256:{item['digest']}",
            variant_id="canonical_exact_hash",
            group_id=group_id,
            split=split_for_fold(fold),
            fold=fold,
            derivative=False,
            evaluation_eligible=True,
            bag_weight=1.0,
            license_name="deposit_CC_BY_4.0_label_accepted_for_experiment",
            provenance_status=item["provenance"],
        )
    return {**summary, "groups": len(folds)}


def enes_metadata(metadata_csv: Path) -> list[dict[str, str]]:
    frame = pd.read_csv(metadata_csv)
    frame = frame[
        frame["cause_stop_engl"].isin(["hunger", "discomfort"])
    ][["file_seq_S", "baby", "cause_stop_engl"]].drop_duplicates()
    mapping = {"hunger": "hungry", "discomfort": "discomfort"}
    return [
        {
            "filename": str(row.file_seq_S),
            "baby": str(row.baby),
            "label": mapping[str(row.cause_stop_engl)],
            "group_id": f"enes:baby:{str(row.baby).lower()}",
        }
        for row in frame.itertuples(index=False)
    ]


def add_enes(
    writer: Writer,
    enes_root: Path,
    metadata_csv: Path,
    seed: int,
) -> dict[str, Any]:
    items = enes_metadata(metadata_csv)
    folds = grouped_folds(items, seed + 2)
    audio_index = {path.name: path for path in enes_root.rglob("*.wav")}
    missing = sorted({item["filename"] for item in items} - set(audio_index))
    if missing:
        raise FileNotFoundError(
            f"EnesBabyCries1 is missing {len(missing)} labelled bouts; first: {missing[:5]}"
        )
    for item in items:
        path = audio_index[item["filename"]]
        group_id = item["group_id"]
        fold = folds[group_id]
        writer.add_source(
            source_path=path,
            source_name="enes_baby_cries_1",
            source_tier="longitudinal_bout",
            source_root=enes_root,
            source_label=item["label"],
            label=item["label"],
            parent_id=f"enes:bout:{path.stem.lower()}",
            variant_id="original_bout",
            group_id=group_id,
            split=split_for_fold(fold),
            fold=fold,
            derivative=False,
            evaluation_eligible=True,
            bag_weight=1.0,
            license_name="OSF_dataset_reuse_terms_require_final_review",
            provenance_status="outcome_informed_cause_label_accepted",
        )
    return {
        "labelled_bouts": len(items),
        "babies": len(folds),
        "class_counts": dict(Counter(item["label"] for item in items)),
        "excluded_loneliness_bouts": 193,
    }


def mendeley_group(path: Path) -> str:
    lower = path.stem.lower()
    for subject in ("natan", "sugianto", "yasin", "yudi"):
        if subject in lower:
            return f"mendeley:subject:{subject}"
    return f"mendeley:unknown:{stable_id(path.name)}"


def add_mendeley(writer: Writer, root: Path) -> dict[str, Any]:
    dataset_root = root / "Infants Cry Sound" / "Dataset"
    label_map = {
        "Hungry": "hungry",
        "Tired": "tired",
        "Uncomfortable": "discomfort",
    }
    paths = sorted(
        path
        for path in dataset_root.rglob("*")
        if path.is_file() and path.parent.name in label_map
    )
    counts: Counter[str] = Counter()
    for path in paths:
        label = label_map[path.parent.name]
        counts[label] += 1
        writer.add_source(
            source_path=path,
            source_name="mendeley_infants_cry_sound",
            source_tier="public_three_class",
            source_root=dataset_root,
            source_label=path.parent.name,
            label=label,
            parent_id=f"mendeley:{stable_id(path.relative_to(dataset_root))}",
            variant_id="original",
            group_id=mendeley_group(path),
            split="train",
            fold=-1,
            derivative=False,
            evaluation_eligible=False,
            bag_weight=1.0,
            license_name="CC_BY_4.0",
            provenance_status="public_deposit_label_accepted_train_only",
        )
    return {
        "files": len(paths),
        "class_counts": dict(counts),
        "policy": "training_only_due_to_small_repeated_subject_collection",
    }


def write_package(writer: Writer, summaries: dict[str, Any]) -> dict[str, Any]:
    records = sorted(
        writer.records,
        key=lambda row: (row["split"], row["label"], row["bag_id"], row["view_index"]),
    )
    manifest = writer.output_root / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        output = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        output.writeheader()
        output.writerows(records)
    label_map_path = writer.output_root / "label_map.json"
    label_map_path.write_text(
        json.dumps({"labels": TYPE_LABELS, "label_to_index": TYPE_TO_INDEX}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    counts = Counter(
        (row["split"], row["source_name"], row["label"])
        for row in records
        if int(row["view_index"]) == 0
    )
    summary = {
        "schema_version": 1,
        "seed": SEED,
        "sample_rate_hz": TARGET_SAMPLE_RATE,
        "view_duration_s": VIEW_SECONDS,
        "labels": TYPE_LABELS,
        "manifest_rows": len(records),
        "bags": len({row["bag_id"] for row in records}),
        "groups": len({row["group_id"] for row in records}),
        "bag_counts": {
            f"{split}:{source}:{label}": count
            for (split, source, label), count in sorted(counts.items())
        },
        "sources": summaries,
        "augmentation_policy": (
            "No augmented audio is stored. Waveform and SpecAugment transforms are "
            "sampled independently on training instances each epoch."
        ),
    }
    summary_path = writer.output_root / "build_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    card = writer.output_root / "DATASET_CARD.md"
    card.write_text(
        "# Merged five-class cry-type dataset v1\n\n"
        "This package merges Donate-a-Cry, InfantCry-DBL, EnesBabyCries1 and "
        "Infant's Cry Sound into the common labels `belly_pain`, `burping`, "
        "`discomfort`, `hungry`, and `tired`. Exact duplicate conflicts and exact "
        "Donate-a-Cry overlaps in DBL are excluded. Related variants and known "
        "subjects/babies never cross splits.\n\n"
        "The labels are accepted for this experiment, but output remains "
        "informational and non-clinical. DBL lacks verified infant identity and "
        "some underlying provenance; its test rows establish only clip-group "
        "separation. Enes `loneliness` is excluded because it is not one of the "
        "five targets. The 63-file Mendeley corpus is training-only.\n\n"
        "Augmentation is applied online to training data only and therefore does "
        "not increase the number of independent babies or episodes.\n",
        encoding="utf-8",
    )
    checksum_targets = [manifest, label_map_path, summary_path, card]
    checksum_targets.extend(sorted(writer.audio_root.rglob("*.wav")))
    checksums = writer.output_root / "checksums.sha256"
    with checksums.open("w", encoding="utf-8") as handle:
        for path in checksum_targets:
            handle.write(f"{sha256(path)}  {path.relative_to(writer.output_root).as_posix()}\n")
    return summary


def main() -> None:
    project = Path(__file__).resolve().parent
    repo = project.parents[1]
    datasets = repo / "ml" / "datasets"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--donate-root",
        type=Path,
        default=datasets / "donateacry-corpus" / "donateacry_corpus_cleaned_and_updated_data",
    )
    parser.add_argument(
        "--rerecorded-root",
        type=Path,
        default=datasets / "donateacry-corpus-rerecorded-mic" / "donateacry_corpus_cleaned_and_updated_data",
    )
    parser.add_argument("--dbl-root", type=Path, default=datasets / "infantcry-dbl-v1")
    parser.add_argument(
        "--mendeley-root",
        type=Path,
        default=datasets / "infants_cry_sound_mendeley",
    )
    parser.add_argument(
        "--enes-root",
        type=Path,
        default=datasets / "enes_baby_cries_1" / "audio_bouts",
    )
    parser.add_argument(
        "--enes-metadata",
        type=Path,
        default=(
            datasets
            / "enes_baby_cries_1"
            / "source_data_for_figures"
            / "fig1a_umap_age~sex_AND_fig2a_umap_age~baby_AND_fig3a_umap_age~cause.csv"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=project / "generated" / "cry_type_merged_v1",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    required = [
        args.donate_root,
        args.rerecorded_root,
        args.dbl_root,
        args.mendeley_root,
        args.enes_root,
        args.enes_metadata,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing source paths: {missing}")
    if args.output_root.exists():
        shutil.rmtree(args.output_root)
    writer = Writer(args.output_root)
    summaries = {
        "donateacry": add_donate(
            writer, args.donate_root, args.rerecorded_root, args.seed
        ),
        "infantcry_dbl": add_dbl(
            writer,
            args.dbl_root,
            args.donate_root,
            args.mendeley_root,
            args.seed,
        ),
        "enes_baby_cries_1": add_enes(
            writer, args.enes_root, args.enes_metadata, args.seed
        ),
        "mendeley_infants_cry_sound": add_mendeley(writer, args.mendeley_root),
    }
    summary = write_package(writer, summaries)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
