#!/usr/bin/env python3
"""Build the grouped, annotation-aware ESP32 cry-trigger dataset.

The output contains fixed one-second supervised windows and full-length weak
positive bags. ICSD keeps its official partitions. ESC-50 and UrbanSound8K use
their native folds. Donate-a-Cry is split by infant UUID, and every original,
derived, or microphone-rerecorded family follows the same group split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import librosa
import numpy as np
import soundfile as sf


SAMPLE_RATE = 16_000
WINDOW_SAMPLES = SAMPLE_RATE
WINDOW_HOP_SAMPLES = SAMPLE_RATE // 4
POSITIVE_MIN_OVERLAP_S = 0.25
NEGATIVE_GUARD_S = 0.20
MAX_POSITIVE_WINDOWS_PER_FILE = 8
MAX_BACKGROUND_WINDOWS_PER_CRY_FILE = 2
MAX_NEGATIVE_WINDOWS_PER_FILE = 4
SPLITS = ("train", "val", "test")
LABELS = ("cry", "non_cry")

UUID_PREFIX_RE = re.compile(
    r"^([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12})-"
)
ESC_NAME_RE = re.compile(r"^(\d+)-(\d+)-([A-Za-z])-(\d+)$")
RERECORDED_ESC_RE = re.compile(
    r"^esc50_(\d+)_(\d+)_([a-z])_(\d+)_", re.IGNORECASE
)
URBAN_NAME_RE = re.compile(r"^(\d+)-(\d+)-(\d+)-(\d+)$")
RERECORDED_URBAN_RE = re.compile(
    r"^urbansound8k_audio_fold(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_", re.IGNORECASE
)


@dataclass(frozen=True)
class ManifestRow:
    filepath: str
    label: str
    split: str
    source_name: str
    domain: str
    annotation_type: str
    group_id: str
    family_id: str
    source_partition: str
    original_path: str
    source_relpath: str
    window_start_s: str
    window_end_s: str
    event_overlap_s: str
    sample_weight: str = "1.0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the grouped, annotation-aware cry-trigger dataset."
    )
    parser.add_argument(
        "--source-root",
        default="./ml/datasets",
        help="Root containing the source datasets.",
    )
    parser.add_argument(
        "--output-root",
        default="./ml/datasets/esp32_trigger_dataset_fixed_v2",
        help="New dataset output directory.",
    )
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument(
        "--limit-files-per-source",
        type=int,
        default=0,
        help="Optional smoke-test limit. Zero processes every file.",
    )
    return parser.parse_args()


def stable_digest(value: str, length: int = 12) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def safe_slug(value: str, max_length: int = 90) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return (slug or "sample")[:max_length]


def load_audio(path: Path) -> np.ndarray:
    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return np.asarray(audio, dtype=np.float32)


def write_pcm16(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(audio, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")


def one_second_window(audio: np.ndarray, start: int) -> np.ndarray:
    window = audio[start : start + WINDOW_SAMPLES]
    if len(window) < WINDOW_SAMPLES:
        window = np.pad(window, (0, WINDOW_SAMPLES - len(window)))
    return np.asarray(window, dtype=np.float32)


def window_starts(sample_count: int, hop_samples: int = WINDOW_HOP_SAMPLES) -> list[int]:
    if sample_count <= WINDOW_SAMPLES:
        return [0]
    final_start = sample_count - WINDOW_SAMPLES
    starts = list(range(0, final_start + 1, hop_samples))
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def merge_intervals(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    ordered = sorted((max(0.0, float(a)), max(0.0, float(b))) for a, b in intervals if b > a)
    merged: list[list[float]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def interval_overlap(start: float, end: float, intervals: Iterable[tuple[float, float]]) -> float:
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b in intervals)


def outside_guard(start: float, end: float, intervals: Iterable[tuple[float, float]]) -> bool:
    for event_start, event_end in intervals:
        if end > event_start - NEGATIVE_GUARD_S and start < event_end + NEGATIVE_GUARD_S:
            return False
    return True


def select_evenly(items: list[tuple], limit: int) -> list[tuple]:
    if limit <= 0 or len(items) <= limit:
        return items
    indices = np.linspace(0, len(items) - 1, num=limit, dtype=int)
    return [items[int(index)] for index in indices]


def prepare_output_root(output_root: Path, clean: bool) -> None:
    if output_root.exists() and clean:
        shutil.rmtree(output_root)
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(f"Output root must be empty unless --clean is used: {output_root}")
    for split in SPLITS:
        for label in LABELS:
            (output_root / split / label).mkdir(parents=True, exist_ok=True)
    (output_root / "manifests").mkdir(parents=True, exist_ok=True)


def build_output_path(
    output_root: Path,
    split: str,
    label: str,
    source_name: str,
    source_key: str,
    start_samples: int | None,
) -> Path:
    start_key = "bag" if start_samples is None else f"s{start_samples:08d}"
    digest = stable_digest(f"{source_name}:{source_key}:{start_key}")
    name = f"{safe_slug(source_name)}_{safe_slug(source_key)}_{start_key}_{digest}.wav"
    return output_root / split / label / name


def make_row(
    output_path: Path,
    label: str,
    split: str,
    source_name: str,
    domain: str,
    annotation_type: str,
    group_id: str,
    family_id: str,
    source_partition: str,
    original_path: Path,
    source_relpath: str,
    start_samples: int | None,
    end_samples: int | None,
    overlap_s: float | None,
) -> ManifestRow:
    dataset_root = output_path.parents[2]
    return ManifestRow(
        filepath=output_path.relative_to(dataset_root).as_posix(),
        label=label,
        split=split,
        source_name=source_name,
        domain=domain,
        annotation_type=annotation_type,
        group_id=group_id,
        family_id=family_id,
        source_partition=source_partition,
        original_path=str(original_path.resolve()),
        source_relpath=source_relpath,
        window_start_s="" if start_samples is None else f"{start_samples / SAMPLE_RATE:.6f}",
        window_end_s="" if end_samples is None else f"{end_samples / SAMPLE_RATE:.6f}",
        event_overlap_s="" if overlap_s is None else f"{overlap_s:.6f}",
    )


def write_window_row(
    rows: list[ManifestRow],
    output_root: Path,
    audio: np.ndarray,
    start_samples: int,
    *,
    label: str,
    split: str,
    source_name: str,
    domain: str,
    group_id: str,
    family_id: str,
    source_partition: str,
    original_path: Path,
    source_relpath: str,
    overlap_s: float,
) -> None:
    output_path = build_output_path(
        output_root, split, label, source_name, source_relpath, start_samples
    )
    write_pcm16(output_path, one_second_window(audio, start_samples))
    rows.append(
        make_row(
            output_path,
            label,
            split,
            source_name,
            domain,
            "strong_window",
            group_id,
            family_id,
            source_partition,
            original_path,
            source_relpath,
            start_samples,
            start_samples + WINDOW_SAMPLES,
            overlap_s,
        )
    )


def write_weak_bag_row(
    rows: list[ManifestRow],
    output_root: Path,
    audio: np.ndarray,
    *,
    split: str,
    source_name: str,
    domain: str,
    group_id: str,
    family_id: str,
    source_partition: str,
    original_path: Path,
    source_relpath: str,
) -> None:
    output_path = build_output_path(
        output_root, split, "cry", source_name, source_relpath, None
    )
    write_pcm16(output_path, audio)
    rows.append(
        make_row(
            output_path,
            "cry",
            split,
            source_name,
            domain,
            "weak_bag",
            group_id,
            family_id,
            source_partition,
            original_path,
            source_relpath,
            None,
            None,
            None,
        )
    )


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def process_icsd_strong(
    rows: list[ManifestRow],
    output_root: Path,
    icsd_root: Path,
    limit: int,
) -> dict[str, int]:
    specs = [
        ("train", "train/synth_strong_train", "train/synth_strong_train.tsv"),
        ("train", "train/real_strong_train", "train/real_strong_train.tsv"),
        ("val", "validation/strong_val", "validation/strong_val.tsv"),
        ("test", "test/real_strong_test", "test/real_strong_test.tsv"),
        ("test", "test/synth_strong_test", "test/synth_strong_test.tsv"),
    ]
    counts: defaultdict[str, int] = defaultdict(int)
    for split, partition, metadata_relpath in specs:
        audio_dir = icsd_root / "data/audio" / partition
        metadata_path = icsd_root / "data/metadata" / metadata_relpath
        annotations: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
        for annotation in read_tsv(metadata_path):
            annotations[annotation["filename"]].append(annotation)

        filenames = sorted(annotations)
        if limit:
            filenames = filenames[:limit]
        for filename in filenames:
            original_path = audio_dir / filename
            if not original_path.exists():
                raise FileNotFoundError(f"Missing ICSD audio: {original_path}")
            audio = load_audio(original_path)
            cry_intervals = merge_intervals(
                (float(item["onset"]), float(item["offset"]))
                for item in annotations[filename]
                if item["event_label"].strip().lower() == "infantcry"
            )
            group_id = f"icsd:{partition}:{Path(filename).stem.lower()}"
            family_id = group_id
            candidates = []
            for start_samples in window_starts(len(audio)):
                start_s = start_samples / SAMPLE_RATE
                end_s = start_s + 1.0
                overlap_s = interval_overlap(start_s, end_s, cry_intervals)
                candidates.append((start_samples, overlap_s, outside_guard(start_s, end_s, cry_intervals)))

            if cry_intervals:
                positive = select_evenly(
                    [item for item in candidates if item[1] >= POSITIVE_MIN_OVERLAP_S],
                    MAX_POSITIVE_WINDOWS_PER_FILE,
                )
                background = select_evenly(
                    [item for item in candidates if item[1] == 0.0 and item[2]],
                    MAX_BACKGROUND_WINDOWS_PER_CRY_FILE,
                )
                for start_samples, overlap_s, _ in positive:
                    write_window_row(
                        rows,
                        output_root,
                        audio,
                        start_samples,
                        label="cry",
                        split=split,
                        source_name="icsd_strong_cry",
                        domain="public_clean",
                        group_id=group_id,
                        family_id=family_id,
                        source_partition=partition,
                        original_path=original_path,
                        source_relpath=f"{partition}/{filename}",
                        overlap_s=overlap_s,
                    )
                    counts[f"{split}:cry"] += 1
                for start_samples, _, _ in background:
                    write_window_row(
                        rows,
                        output_root,
                        audio,
                        start_samples,
                        label="non_cry",
                        split=split,
                        source_name="icsd_cry_background",
                        domain="public_clean",
                        group_id=group_id,
                        family_id=family_id,
                        source_partition=partition,
                        original_path=original_path,
                        source_relpath=f"{partition}/{filename}",
                        overlap_s=0.0,
                    )
                    counts[f"{split}:non_cry_background"] += 1
            else:
                negative = select_evenly(candidates, MAX_NEGATIVE_WINDOWS_PER_FILE)
                for start_samples, _, _ in negative:
                    write_window_row(
                        rows,
                        output_root,
                        audio,
                        start_samples,
                        label="non_cry",
                        split=split,
                        source_name="icsd_strong_snoring",
                        domain="public_clean",
                        group_id=group_id,
                        family_id=family_id,
                        source_partition=partition,
                        original_path=original_path,
                        source_relpath=f"{partition}/{filename}",
                        overlap_s=0.0,
                    )
                    counts[f"{split}:non_cry_snoring"] += 1
    return dict(counts)


def process_icsd_weak(
    rows: list[ManifestRow],
    output_root: Path,
    icsd_root: Path,
    limit: int,
) -> dict[str, int]:
    metadata = read_tsv(icsd_root / "data/metadata/train/weak.tsv")
    if limit:
        metadata = metadata[:limit]
    counts: defaultdict[str, int] = defaultdict(int)
    for item in metadata:
        filename = item["filename"]
        original_path = icsd_root / "data/audio/train/weak" / filename
        audio = load_audio(original_path)
        source_relpath = f"train/weak/{filename}"
        group_id = f"icsd:train/weak:{Path(filename).stem.lower()}"
        if "Infantcry" in item["event_labels"]:
            write_weak_bag_row(
                rows,
                output_root,
                audio,
                split="train",
                source_name="icsd_weak_cry",
                domain="public_clean",
                group_id=group_id,
                family_id=group_id,
                source_partition="train/weak",
                original_path=original_path,
                source_relpath=source_relpath,
            )
            counts["train:cry_weak"] += 1
        else:
            for start_samples in select_evenly(
                [(start,) for start in window_starts(len(audio))],
                MAX_NEGATIVE_WINDOWS_PER_FILE,
            ):
                write_window_row(
                    rows,
                    output_root,
                    audio,
                    start_samples[0],
                    label="non_cry",
                    split="train",
                    source_name="icsd_weak_snoring",
                    domain="public_clean",
                    group_id=group_id,
                    family_id=group_id,
                    source_partition="train/weak",
                    original_path=original_path,
                    source_relpath=source_relpath,
                    overlap_s=0.0,
                )
                counts["train:non_cry_weak_snoring"] += 1
    return dict(counts)


def donate_subject_id(path: Path) -> str:
    stem = path.stem.removesuffix("_rerecorded")
    match = UUID_PREFIX_RE.match(stem)
    return (match.group(1) if match else stem).lower()


def donate_family_id(path: Path) -> str:
    return path.stem.removesuffix("_rerecorded").lower()


def allocate_group_splits(group_ids: list[str], seed: int) -> dict[str, str]:
    shuffled = sorted(set(group_ids))
    random.Random(seed).shuffle(shuffled)
    total = len(shuffled)
    train_end = round(total * 0.70)
    val_end = train_end + round(total * 0.15)
    result = {}
    for index, group_id in enumerate(shuffled):
        result[group_id] = "train" if index < train_end else "val" if index < val_end else "test"
    return result


def process_donate_a_cry(
    rows: list[ManifestRow],
    output_root: Path,
    datasets_root: Path,
    seed: int,
    limit: int,
) -> dict[str, int]:
    original_root = datasets_root / "donateacry-corpus/donateacry_corpus_cleaned_and_updated_data"
    rerecorded_root = datasets_root / "donateacry-corpus-rerecorded-mic/donateacry_corpus_cleaned_and_updated_data"
    originals = sorted(original_root.rglob("*.wav"))
    rerecorded = sorted(rerecorded_root.rglob("*.wav"))
    group_splits = allocate_group_splits(
        [f"donate:{donate_subject_id(path)}" for path in originals], seed
    )
    counts: defaultdict[str, int] = defaultdict(int)
    for source_name, domain, source_root, paths in (
        ("donateacry_original", "public_clean", original_root, originals),
        ("donateacry_rerecorded", "target_microphone_rerecorded", rerecorded_root, rerecorded),
    ):
        if limit:
            paths = paths[:limit]
        for original_path in paths:
            relpath = original_path.relative_to(source_root).as_posix()
            group_id = f"donate:{donate_subject_id(original_path)}"
            split = group_splits[group_id]
            family_id = f"donate_recording:{donate_family_id(original_path)}"
            write_weak_bag_row(
                rows,
                output_root,
                load_audio(original_path),
                split=split,
                source_name=source_name,
                domain=domain,
                group_id=group_id,
                family_id=family_id,
                source_partition="grouped_70_15_15",
                original_path=original_path,
                source_relpath=relpath,
            )
            counts[f"{split}:{source_name}"] += 1
    return dict(counts)


def esc_split(fold: int) -> str:
    return "train" if fold <= 3 else "val" if fold == 4 else "test"


def urban_split(fold: int) -> str:
    return "train" if fold <= 8 else "val" if fold == 9 else "test"


def process_negative_file(
    rows: list[ManifestRow],
    output_root: Path,
    original_path: Path,
    *,
    split: str,
    source_name: str,
    domain: str,
    group_id: str,
    family_id: str,
    source_partition: str,
    source_relpath: str,
) -> int:
    audio = load_audio(original_path)
    starts = select_evenly(
        [(start,) for start in window_starts(len(audio))], MAX_NEGATIVE_WINDOWS_PER_FILE
    )
    for (start_samples,) in starts:
        write_window_row(
            rows,
            output_root,
            audio,
            start_samples,
            label="non_cry",
            split=split,
            source_name=source_name,
            domain=domain,
            group_id=group_id,
            family_id=family_id,
            source_partition=source_partition,
            original_path=original_path,
            source_relpath=source_relpath,
            overlap_s=0.0,
        )
    return len(starts)


def process_esc50(
    rows: list[ManifestRow], output_root: Path, datasets_root: Path, limit: int
) -> dict[str, int]:
    source_root = datasets_root / "ESC-50"
    paths = sorted(source_root.rglob("*.wav"))
    if limit:
        paths = paths[:limit]
    counts: defaultdict[str, int] = defaultdict(int)
    for original_path in paths:
        match = ESC_NAME_RE.match(original_path.stem)
        if not match:
            raise ValueError(f"Unexpected ESC-50 filename: {original_path.name}")
        fold = int(match.group(1))
        recording_id = int(match.group(2))
        take = match.group(3).lower()
        category = int(match.group(4))
        split = esc_split(fold)
        count = process_negative_file(
            rows,
            output_root,
            original_path,
            split=split,
            source_name="esc50",
            domain="public_clean",
            group_id=f"esc50:{fold}:{recording_id}:{take}:{category}",
            family_id=f"esc50_clip:{original_path.stem.lower()}",
            source_partition=f"fold{fold}",
            source_relpath=original_path.relative_to(source_root).as_posix(),
        )
        counts[f"{split}:esc50"] += count
    return dict(counts)


def urban_fold(path: Path) -> int:
    match = re.search(r"fold(\d+)", path.as_posix(), re.IGNORECASE)
    if not match:
        raise ValueError(f"Cannot determine UrbanSound8K fold: {path}")
    return int(match.group(1))


def process_urbansound(
    rows: list[ManifestRow], output_root: Path, datasets_root: Path, limit: int
) -> dict[str, int]:
    source_root = datasets_root / "UrbanSound8K"
    paths = sorted(source_root.rglob("*.wav"))
    if limit:
        paths = paths[:limit]
    counts: defaultdict[str, int] = defaultdict(int)
    for original_path in paths:
        match = URBAN_NAME_RE.match(original_path.stem)
        if not match:
            raise ValueError(f"Unexpected UrbanSound8K filename: {original_path.name}")
        recording_id, class_id, occurrence_id, _slice_id = map(int, match.groups())
        fold = urban_fold(original_path)
        split = urban_split(fold)
        count = process_negative_file(
            rows,
            output_root,
            original_path,
            split=split,
            source_name="urbansound8k",
            domain="public_clean",
            group_id=f"urbansound8k:{fold}:{recording_id}:{class_id}:{occurrence_id}",
            family_id=f"urbansound8k_clip:{original_path.stem.lower()}",
            source_partition=f"fold{fold}",
            source_relpath=original_path.relative_to(source_root).as_posix(),
        )
        counts[f"{split}:urbansound8k"] += count
    return dict(counts)


def process_rerecorded_negatives(
    rows: list[ManifestRow], output_root: Path, datasets_root: Path, limit: int
) -> dict[str, int]:
    source_root = datasets_root / "esp32_trigger_dataset_rerecorded_mic_noncry_random_run/non_cry"
    paths = sorted(source_root.rglob("*.wav"))
    if limit:
        paths = paths[:limit]
    counts: defaultdict[str, int] = defaultdict(int)
    for original_path in paths:
        stem = original_path.stem.removesuffix("_rerecorded")
        esc_match = RERECORDED_ESC_RE.match(stem)
        urban_match = RERECORDED_URBAN_RE.match(stem)
        if esc_match:
            fold = int(esc_match.group(1))
            recording_id = int(esc_match.group(2))
            take = esc_match.group(3).lower()
            category = int(esc_match.group(4))
            split = esc_split(fold)
            group_id = f"esc50:{fold}:{recording_id}:{take}:{category}"
            family_id = f"rerecorded:{stem.lower()}"
            partition = f"esc50_fold{fold}"
        elif urban_match:
            fold, recording_id, class_id, occurrence_id, _slice_id = map(
                int, urban_match.groups()
            )
            split = urban_split(fold)
            group_id = f"urbansound8k:{fold}:{recording_id}:{class_id}:{occurrence_id}"
            family_id = f"rerecorded:{stem.lower()}"
            partition = f"urbansound8k_fold{fold}"
        else:
            raise ValueError(f"Cannot group rerecorded negative: {original_path.name}")
        count = process_negative_file(
            rows,
            output_root,
            original_path,
            split=split,
            source_name="target_mic_rerecorded_noncry",
            domain="target_microphone_rerecorded",
            group_id=group_id,
            family_id=family_id,
            source_partition=partition,
            source_relpath=original_path.relative_to(source_root).as_posix(),
        )
        counts[f"{split}:target_mic_rerecorded_noncry"] += count
    return dict(counts)


def assign_training_weights(rows: list[ManifestRow]) -> list[ManifestRow]:
    train_counts: defaultdict[tuple[str, str], int] = defaultdict(int)
    train_sources: defaultdict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row.split == "train":
            train_counts[(row.label, row.source_name)] += 1
            train_sources[row.label].add(row.source_name)
    total_train = sum(1 for row in rows if row.split == "train")
    weighted_rows = []
    for row in rows:
        weight = 1.0
        if row.split == "train":
            source_count = train_counts[(row.label, row.source_name)]
            source_total = len(train_sources[row.label])
            weight = (total_train / 2.0) / (source_total * source_count)
        weighted_rows.append(
            ManifestRow(**{**row.__dict__, "sample_weight": f"{weight:.8f}"})
        )
    return weighted_rows


def write_manifest(rows: list[ManifestRow], output_root: Path) -> Path:
    manifest_path = output_root / "manifests/manifest.csv"
    fieldnames = list(ManifestRow.__dataclass_fields__)
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(row.__dict__ for row in rows)
    return manifest_path


def audit_rows(rows: list[ManifestRow]) -> dict:
    group_splits: defaultdict[str, set[str]] = defaultdict(set)
    family_splits: defaultdict[str, set[str]] = defaultdict(set)
    counts: defaultdict[str, int] = defaultdict(int)
    source_counts: defaultdict[str, int] = defaultdict(int)
    annotation_counts: defaultdict[str, int] = defaultdict(int)
    domain_counts: defaultdict[str, int] = defaultdict(int)
    for row in rows:
        group_splits[row.group_id].add(row.split)
        family_splits[row.family_id].add(row.split)
        counts[f"{row.split}:{row.label}"] += 1
        source_counts[f"{row.split}:{row.label}:{row.source_name}"] += 1
        annotation_counts[f"{row.split}:{row.annotation_type}"] += 1
        domain_counts[f"{row.split}:{row.domain}"] += 1
    leaking_groups = {key: sorted(value) for key, value in group_splits.items() if len(value) > 1}
    leaking_families = {key: sorted(value) for key, value in family_splits.items() if len(value) > 1}
    if leaking_groups or leaking_families:
        raise AssertionError(
            f"Split leakage detected: groups={len(leaking_groups)} families={len(leaking_families)}"
        )
    return {
        "row_count": len(rows),
        "counts_by_split_and_label": dict(sorted(counts.items())),
        "counts_by_source": dict(sorted(source_counts.items())),
        "counts_by_annotation_type": dict(sorted(annotation_counts.items())),
        "counts_by_domain": dict(sorted(domain_counts.items())),
        "unique_groups": len(group_splits),
        "unique_families": len(family_splits),
        "leaking_groups": 0,
        "leaking_families": 0,
    }


def main() -> int:
    args = parse_args()
    datasets_root = Path(args.source_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    prepare_output_root(output_root, args.clean)

    rows: list[ManifestRow] = []
    component_counts = {}
    print("Building ICSD strongly annotated windows...", flush=True)
    component_counts["icsd_strong"] = process_icsd_strong(
        rows, output_root, datasets_root / "ICSD", args.limit_files_per_source
    )
    print(f"Rows after ICSD strong: {len(rows)}", flush=True)
    print("Building ICSD weak examples...", flush=True)
    component_counts["icsd_weak"] = process_icsd_weak(
        rows, output_root, datasets_root / "ICSD", args.limit_files_per_source
    )
    print(f"Rows after ICSD weak: {len(rows)}", flush=True)
    print("Building grouped Donate-a-Cry examples...", flush=True)
    component_counts["donate_a_cry"] = process_donate_a_cry(
        rows,
        output_root,
        datasets_root,
        args.seed,
        args.limit_files_per_source,
    )
    print(f"Rows after Donate-a-Cry: {len(rows)}", flush=True)
    print("Building ESC-50 negative windows...", flush=True)
    component_counts["esc50"] = process_esc50(
        rows, output_root, datasets_root, args.limit_files_per_source
    )
    print(f"Rows after ESC-50: {len(rows)}", flush=True)
    print("Building UrbanSound8K negative windows...", flush=True)
    component_counts["urbansound8k"] = process_urbansound(
        rows, output_root, datasets_root, args.limit_files_per_source
    )
    print(f"Rows after UrbanSound8K: {len(rows)}", flush=True)
    print("Building grouped target-microphone negative windows...", flush=True)
    component_counts["target_mic_rerecorded_noncry"] = process_rerecorded_negatives(
        rows, output_root, datasets_root, args.limit_files_per_source
    )
    print(f"Rows after target-microphone negatives: {len(rows)}", flush=True)

    rows = assign_training_weights(rows)
    rows.sort(key=lambda row: (SPLITS.index(row.split), LABELS.index(row.label), row.filepath))
    manifest_path = write_manifest(rows, output_root)
    audit = audit_rows(rows)
    summary = {
        "schema_version": 2,
        "builder": str(Path(__file__).resolve()),
        "source_root": str(datasets_root),
        "output_root": str(output_root),
        "manifest_path": str(manifest_path),
        "seed": args.seed,
        "sample_rate_hz": SAMPLE_RATE,
        "window_duration_s": 1.0,
        "window_hop_s": WINDOW_HOP_SAMPLES / SAMPLE_RATE,
        "positive_min_overlap_s": POSITIVE_MIN_OVERLAP_S,
        "negative_guard_s": NEGATIVE_GUARD_S,
        "max_positive_windows_per_file": MAX_POSITIVE_WINDOWS_PER_FILE,
        "max_background_windows_per_cry_file": MAX_BACKGROUND_WINDOWS_PER_CRY_FILE,
        "max_negative_windows_per_file": MAX_NEGATIVE_WINDOWS_PER_FILE,
        "limit_files_per_source": args.limit_files_per_source,
        "component_counts": component_counts,
        "audit": audit,
    }
    summary_path = output_root / "build_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
