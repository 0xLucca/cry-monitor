#!/usr/bin/env python3
"""Build the leakage-safe raspberry_binary_v2 cry/no-cry dataset.

Version 2 replaces padded one-second auxiliary examples with natural two-second
windows, derives ICSD labels from event timestamps, retains weak cry bags for MIL,
and adds verified human-vocal and domestic-sound hard negatives.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

DATASET_VERSION = "raspberry_binary_v2"
SAMPLE_RATE = 16_000
STRONG_SAMPLES = 2 * SAMPLE_RATE
WEAK_SAMPLES = 5 * SAMPLE_RATE
DONATE_FOLD_SPLITS = {
    "0": "test",
    "1": "val",
    "2": "train",
    "3": "train",
    "4": "train",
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
    "negative_subtype",
    "event_labels",
    "view_index",
    "window_start_s",
    "window_end_s",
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

DEFAULT_DATASETS_ROOT = Path(__file__).resolve().parents[1] / "datasets"
LOCAL_NEGATIVE_DIRS = {
    "esc50": "ESC-50",
    "urbansound8k": "UrbanSound8K",
    "target_mic_rerecorded_noncry": "esp32_trigger_dataset_rerecorded_mic_noncry_random_run/non_cry",
}
LOCAL_NEGATIVE_CAPS = {
    "urbansound8k": {"train": 2000, "val": 400, "test": 400},
    "target_mic_rerecorded_noncry": {"train": 1500, "val": 350, "test": 350},
    "esc50": {"train": 800, "val": 200, "test": 200},
}
ICSD_STRONG_CAPS = {
    "icsd_strong_cry": {"train": 7000, "val": 1400, "test": 1400},
    "icsd_cry_background": {"train": 2500, "val": 600, "test": 600},
    "icsd_strong_snoring": {"train": 2500, "val": 600, "test": 600},
}
VOCALSOUND_CATEGORY_CAPS = {
    "train": {
        "laughter": 1500,
        "cough": 700,
        "sigh": 700,
        "sneeze": 700,
        "sniff": 700,
        "throatclearing": 700,
    },
    "val": {
        "laughter": 300,
        "cough": 140,
        "sigh": 140,
        "sneeze": 140,
        "sniff": 140,
        "throatclearing": 140,
    },
    "test": {
        "laughter": 350,
        "cough": 170,
        "sigh": 170,
        "sneeze": 170,
        "sniff": 170,
        "throatclearing": 170,
    },
}


@dataclass(frozen=True)
class StrongCandidate:
    source_path: Path
    source_relpath: str
    split: str
    source_name: str
    source_partition: str
    group_id: str
    start_s: float
    cry_overlap_s: float
    snore_overlap_s: float
    event_labels: str


def stable_id(*parts: object, length: int = 24) -> str:
    value = "\x1f".join(str(part) for part in parts)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def stable_rank(*parts: object) -> str:
    return hashlib.sha256(
        "\x1f".join(str(part) for part in parts).encode("utf-8")
    ).hexdigest()


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def resample(waveform: np.ndarray, source_rate: int) -> np.ndarray:
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if source_rate == SAMPLE_RATE:
        return waveform.astype(np.float32, copy=False)
    divisor = math.gcd(source_rate, SAMPLE_RATE)
    return resample_poly(
        waveform,
        SAMPLE_RATE // divisor,
        source_rate // divisor,
    ).astype(np.float32)


def read_mono(path: Path) -> np.ndarray:
    waveform, rate = sf.read(path, dtype="float32", always_2d=False)
    return resample(np.asarray(waveform), int(rate))


def write_pcm16(path: Path, waveform: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        path,
        np.clip(waveform, -1.0, 1.0),
        SAMPLE_RATE,
        subtype="PCM_16",
    )
    return sha256(path)


def overlap(events: list[tuple[float, float]], start: float, end: float) -> float:
    return sum(max(0.0, min(offset, end) - max(onset, start)) for onset, offset in events)


class DatasetBuilder:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root
        self.records: list[dict[str, Any]] = []
        self.source_hash_cache: dict[Path, str] = {}

    def source_hash(self, path: Path) -> str:
        if path not in self.source_hash_cache:
            self.source_hash_cache[path] = sha256(path)
        return self.source_hash_cache[path]

    def add_existing(
        self,
        source_audio: Path,
        *,
        example_key: tuple[object, ...],
        bag_id: str,
        parent_id: str,
        variant_id: str,
        group_id: str,
        label: int,
        split: str,
        source_name: str,
        source_tier: str,
        source_partition: str,
        source_relpath: str,
        domain: str,
        annotation_type: str,
        negative_subtype: str = "",
        event_labels: str = "",
        view_index: int = 0,
        window_start_s: float = 0.0,
        valid_duration_s: float = 2.0,
        sample_weight: float = 1.0,
        hard_negative: bool = False,
        mining_score: str = "",
        evaluation_eligible: bool = True,
        license_status: str = "",
        provenance_status: str = "",
        source_sha: str | None = None,
        prepared_sha: str | None = None,
    ) -> None:
        example_id = stable_id(DATASET_VERSION, *example_key)
        relative = (
            Path("audio")
            / split
            / ("cry" if label else "non_cry")
            / f"{example_id}.wav"
        )
        destination = self.output_root / relative
        link_or_copy(source_audio, destination)
        duration_s = sf.info(destination).duration
        self.records.append(
            {
                "example_id": example_id,
                "audio_path": relative.as_posix(),
                "bag_id": bag_id,
                "parent_id": parent_id,
                "variant_id": variant_id,
                "group_id": group_id,
                "label": label,
                "split": split,
                "source_name": source_name,
                "source_tier": source_tier,
                "source_partition": source_partition,
                "source_relpath": source_relpath,
                "domain": domain,
                "annotation_type": annotation_type,
                "negative_subtype": negative_subtype,
                "event_labels": event_labels,
                "view_index": view_index,
                "window_start_s": round(window_start_s, 6),
                "window_end_s": round(window_start_s + duration_s, 6),
                "valid_start_s": 0.0,
                "valid_duration_s": round(valid_duration_s, 6),
                "sample_weight": round(sample_weight, 8),
                "hard_negative": int(hard_negative),
                "mining_score": mining_score,
                "evaluation_eligible": int(evaluation_eligible),
                "license_status": license_status,
                "provenance_status": provenance_status,
                "source_sha256": source_sha or self.source_hash(source_audio),
                "prepared_sha256": prepared_sha or sha256(destination),
            }
        )

    def add_waveform(
        self,
        waveform: np.ndarray,
        source_audio: Path,
        **metadata: Any,
    ) -> None:
        rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))
        if rms < 1e-5:
            return
        example_key = tuple(metadata.pop("example_key"))
        example_id = stable_id(DATASET_VERSION, *example_key)
        split = str(metadata["split"])
        label = int(metadata["label"])
        relative = (
            Path("audio")
            / split
            / ("cry" if label else "non_cry")
            / f"{example_id}.wav"
        )
        prepared_sha = write_pcm16(self.output_root / relative, waveform)
        self.add_existing(
            self.output_root / relative,
            example_key=example_key,
            prepared_sha=prepared_sha,
            source_sha=self.source_hash(source_audio),
            **metadata,
        )


def add_donate(builder: DatasetBuilder, prepared_root: Path) -> None:
    with (prepared_root / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["source_dataset"] == "donateacry"
        ]
    family_indices: defaultdict[str, list[int]] = defaultdict(list)
    for row in rows:
        split = DONATE_FOLD_SPLITS[row["cv_fold"]]
        source_audio = prepared_root / row["audio_path"]
        source_name = (
            "donateacry_rerecorded"
            if row["variant_id"] == "target_mic_rerecorded"
            else "donateacry_original"
        )
        builder.add_existing(
            source_audio,
            example_key=("donate", row["example_id"], split),
            bag_id=f"weak:{row['parent_id']}|{row['variant_id']}",
            parent_id=row["parent_id"],
            variant_id=row["variant_id"],
            group_id=row["group_id"],
            label=1,
            split=split,
            source_name=source_name,
            source_tier=row["source_tier"],
            source_partition=f"donate_grouped_fold_{row['cv_fold']}",
            source_relpath=row["source_relpath"],
            domain=(
                "target_microphone_rerecorded"
                if row["variant_id"] == "target_mic_rerecorded"
                else "public_clean"
            ),
            annotation_type="weak_bag",
            event_labels="infant_cry_weak",
            view_index=int(row["view_index"]),
            window_start_s=float(row["view_start_s"]),
            valid_duration_s=float(row["view_valid_duration_s"]),
            sample_weight=float(row["parent_view_weight"]),
            evaluation_eligible=True,
            license_status=row["license_status"],
            provenance_status=row["provenance_status"],
            source_sha=row["source_sha256"],
            prepared_sha=row["prepared_sha256"],
        )
        family_indices[row["parent_id"]].append(len(builder.records) - 1)
    for indices in family_indices.values():
        weight = 1.0 / len(indices)
        for index in indices:
            builder.records[index]["sample_weight"] = round(weight, 8)


def read_strong_metadata(
    path: Path,
) -> dict[str, dict[str, list[tuple[float, float]]]]:
    result: defaultdict[str, defaultdict[str, list[tuple[float, float]]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            result[row["filename"]][row["event_label"]].append(
                (float(row["onset"]), float(row["offset"]))
            )
    return {filename: dict(labels) for filename, labels in result.items()}


def choose_candidates(
    candidates: Iterable[StrongCandidate],
    caps: dict[str, dict[str, int]],
) -> list[StrongCandidate]:
    grouped: defaultdict[tuple[str, str], list[StrongCandidate]] = defaultdict(list)
    for candidate in candidates:
        grouped[(candidate.source_name, candidate.split)].append(candidate)
    selected = []
    for (source_name, split), items in grouped.items():
        items.sort(
            key=lambda item: stable_rank(
                "icsd-strong",
                item.source_partition,
                item.source_relpath,
                item.start_s,
                source_name,
            )
        )
        selected.extend(items[: caps[source_name][split]])
    return selected


def deduplicate_icsd_candidates(
    candidates: list[StrongCandidate],
) -> list[StrongCandidate]:
    by_path: defaultdict[Path, list[StrongCandidate]] = defaultdict(list)
    for candidate in candidates:
        by_path[candidate.source_path].append(candidate)
    by_hash: defaultdict[str, list[Path]] = defaultdict(list)
    for index, source_path in enumerate(sorted(by_path), start=1):
        by_hash[sha256(source_path)].append(source_path)
        if index % 2000 == 0:
            print(
                f"ICSD source deduplication hashes: {index}/{len(by_path)}",
                flush=True,
            )
    split_priority = {"train": 0, "val": 1, "test": 2}
    canonical_paths = set()
    duplicates_removed = 0
    for paths in by_hash.values():
        canonical = min(
            paths,
            key=lambda path: (
                -split_priority[by_path[path][0].split],
                path.as_posix(),
            ),
        )
        canonical_paths.add(canonical)
        duplicates_removed += len(paths) - 1
    print(
        f"ICSD exact duplicate source files removed before splitting: "
        f"{duplicates_removed}",
        flush=True,
    )
    return [
        candidate
        for candidate in candidates
        if candidate.source_path in canonical_paths
    ]


def collect_icsd_candidates(icsd_root: Path) -> list[StrongCandidate]:
    definitions = [
        (
            "train",
            "real_strong_train",
            "metadata/train/real_strong_train.tsv",
        ),
        (
            "train",
            "synth_strong_train",
            "metadata/train/synth_strong_train.tsv",
        ),
        (
            "val",
            "strong_val",
            "metadata/validation/strong_val.tsv",
        ),
        (
            "test",
            "real_strong_test",
            "metadata/test/real_strong_test.tsv",
        ),
        (
            "test",
            "synth_strong_test",
            "metadata/test/synth_strong_test.tsv",
        ),
    ]
    candidates = []
    for split, partition, metadata_relative in definitions:
        metadata = read_strong_metadata(icsd_root / metadata_relative)
        audio_partition = {
            "train": "train",
            "val": "validation",
            "test": "test",
        }[split]
        for filename, labels in metadata.items():
            source_path = icsd_root / "audio" / audio_partition / partition / filename
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
            duration = sf.info(source_path).duration
            cry_events = labels.get("Infantcry", [])
            snore_events = labels.get("Snoring", [])
            per_file: defaultdict[str, list[StrongCandidate]] = defaultdict(list)
            for start_s in np.arange(0.0, duration - 2.0 + 1e-6, 1.0):
                start_s = float(start_s)
                cry_s = overlap(cry_events, start_s, start_s + 2.0)
                snore_s = overlap(snore_events, start_s, start_s + 2.0)
                expanded_cry = overlap(
                    cry_events,
                    max(0.0, start_s - 0.25),
                    min(duration, start_s + 2.25),
                )
                if cry_s >= 0.5:
                    source_name = "icsd_strong_cry"
                    events = "Infantcry"
                elif cry_s == 0.0 and snore_s >= 0.5:
                    source_name = "icsd_strong_snoring"
                    events = "Snoring"
                elif expanded_cry == 0.0 and snore_s == 0.0:
                    source_name = "icsd_cry_background"
                    events = "background"
                else:
                    continue
                per_file[source_name].append(
                    StrongCandidate(
                        source_path=source_path,
                        source_relpath=(
                            f"audio/{audio_partition}/{partition}/{filename}"
                        ),
                        split=split,
                        source_name=source_name,
                        source_partition=partition,
                        group_id=f"icsd:{partition}:{filename}",
                        start_s=start_s,
                        cry_overlap_s=cry_s,
                        snore_overlap_s=snore_s,
                        event_labels=events,
                    )
                )
            for source_name, file_candidates in per_file.items():
                per_file_limit = 2 if source_name == "icsd_strong_cry" else 1
                file_candidates.sort(
                    key=lambda item: (
                        -(
                            item.cry_overlap_s
                            if source_name == "icsd_strong_cry"
                            else item.snore_overlap_s
                        ),
                        stable_rank(item.source_relpath, item.start_s, source_name),
                    )
                )
                candidates.extend(file_candidates[:per_file_limit])
    return candidates


def add_icsd_strong(builder: DatasetBuilder, icsd_root: Path) -> set[str]:
    candidates = choose_candidates(
        deduplicate_icsd_candidates(collect_icsd_candidates(icsd_root)),
        ICSD_STRONG_CAPS,
    )
    by_source: defaultdict[Path, list[StrongCandidate]] = defaultdict(list)
    for candidate in candidates:
        by_source[candidate.source_path].append(candidate)
    processed = 0
    for source_path, source_candidates in sorted(by_source.items()):
        waveform = read_mono(source_path)
        for candidate in source_candidates:
            start_sample = round(candidate.start_s * SAMPLE_RATE)
            clip = waveform[start_sample : start_sample + STRONG_SAMPLES]
            if len(clip) != STRONG_SAMPLES:
                raise ValueError(f"Short ICSD crop: {source_path}@{candidate.start_s}")
            label = int(candidate.source_name == "icsd_strong_cry")
            builder.add_waveform(
                clip,
                source_path,
                example_key=(
                    "icsd-strong",
                    candidate.source_partition,
                    candidate.source_relpath,
                    candidate.start_s,
                    candidate.source_name,
                ),
                bag_id=f"strong:{candidate.group_id}:{candidate.start_s:.3f}",
                parent_id=candidate.group_id,
                variant_id="canonical",
                group_id=candidate.group_id,
                label=label,
                split=candidate.split,
                source_name=candidate.source_name,
                source_tier=candidate.source_name,
                source_partition=candidate.source_partition,
                source_relpath=candidate.source_relpath,
                domain="public_clean",
                annotation_type="strong_window",
                negative_subtype=(
                    ""
                    if label
                    else "snoring"
                    if candidate.source_name == "icsd_strong_snoring"
                    else "cry_recording_background"
                ),
                event_labels=candidate.event_labels,
                view_index=0,
                window_start_s=candidate.start_s,
                valid_duration_s=2.0,
                sample_weight=1.0,
                hard_negative=not label,
                evaluation_eligible=True,
                license_status="ICSD_source_audio_rights_require_review",
                provenance_status="published_icsd_metadata",
            )
            processed += 1
        if processed % 1000 == 0:
            print(f"ICSD strong windows written: {processed}/{len(candidates)}", flush=True)
    print(f"ICSD strong windows written: {processed}/{len(candidates)}", flush=True)
    return {builder.source_hash(path) for path in by_source}


def add_icsd_weak(
    builder: DatasetBuilder,
    icsd_root: Path,
    excluded_source_hashes: set[str],
) -> None:
    metadata_path = icsd_root / "metadata/train/weak.tsv"
    with metadata_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    by_label: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_label[row["event_labels"]].append(row)
    for event_label, label_rows in by_label.items():
        label_rows.sort(key=lambda row: stable_rank("icsd-weak", row["filename"]))
        accepted = 0
        seen_hashes: set[str] = set()
        for row in label_rows:
            source_path = icsd_root / "audio/train/weak" / row["filename"]
            source_hash = builder.source_hash(source_path)
            if source_hash in excluded_source_hashes or source_hash in seen_hashes:
                continue
            waveform = read_mono(source_path)
            if len(waveform) < WEAK_SAMPLES:
                continue
            seen_hashes.add(source_hash)
            starts = [0]
            last = len(waveform) - WEAK_SAMPLES
            if last > 0:
                starts.append(last)
            views = []
            for start_sample in starts:
                clip = waveform[start_sample : start_sample + WEAK_SAMPLES]
                rms = float(np.sqrt(np.mean(np.square(clip, dtype=np.float64))))
                if rms >= 1e-5:
                    views.append((start_sample, clip))
            if not views:
                continue
            label = int(event_label == "Infantcry")
            parent_id = f"icsd:weak:{row['filename']}"
            for view_index, (start_sample, clip) in enumerate(views):
                builder.add_waveform(
                    clip,
                    source_path,
                    example_key=("icsd-weak", row["filename"], view_index),
                    bag_id=f"weak:{parent_id}",
                    parent_id=parent_id,
                    variant_id="canonical",
                    group_id=parent_id,
                    label=label,
                    split="train",
                    source_name=(
                        "icsd_weak_cry" if label else "icsd_weak_snoring"
                    ),
                    source_tier="icsd_weak",
                    source_partition="weak_train",
                    source_relpath=f"audio/train/weak/{row['filename']}",
                    domain="public_clean",
                    annotation_type="weak_bag",
                    negative_subtype="" if label else "snoring",
                    event_labels=event_label,
                    view_index=view_index,
                    window_start_s=start_sample / SAMPLE_RATE,
                    valid_duration_s=5.0,
                    sample_weight=1.0 / len(views),
                    hard_negative=not label,
                    evaluation_eligible=False,
                    license_status="ICSD_source_audio_rights_require_review",
                    provenance_status="published_icsd_metadata",
                )
            accepted += 1
            if accepted >= 600:
                break
        if accepted < 600:
            raise ValueError(
                f"Only {accepted} unique ICSD weak {event_label} recordings available"
            )


def add_local_negatives(
    builder: DatasetBuilder, v3_manifest: Path, datasets_root: Path | None = None
) -> None:
    with v3_manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_source_path: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        if row["source_name"] not in LOCAL_NEGATIVE_CAPS:
            continue
        key = (row["source_name"], row["source_relpath"])
        existing = by_source_path.setdefault(key, row)
        if existing["split"] != row["split"] or existing["group_id"] != row["group_id"]:
            raise ValueError(f"Inconsistent source grouping for {key}")
    corpus_root = datasets_root or DEFAULT_DATASETS_ROOT
    grouped: defaultdict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for (source_name, relative_path), row in by_source_path.items():
        source_path = corpus_root / LOCAL_NEGATIVE_DIRS[source_name] / relative_path
        if not source_path.is_file():
            # Older manifests may still point to a local copy outside ml/datasets.
            original = Path(row.get("original_path", ""))
            if datasets_root is not None or not original.is_file():
                raise FileNotFoundError(
                    f"Missing {source_name} recording {source_path} from {v3_manifest}"
                )
            source_path = original
        if sf.info(source_path).duration >= 2.0:
            row["local_path"] = str(source_path)
            grouped[(source_name, row["split"])].append(row)
    selected = []
    for (source_name, split), source_rows in grouped.items():
        source_rows.sort(
            key=lambda row: stable_rank(
                "local-negative", source_name, row["group_id"], row["source_relpath"]
            )
        )
        selected.extend(source_rows[: LOCAL_NEGATIVE_CAPS[source_name][split]])
    for index, row in enumerate(selected, start=1):
        source_path = Path(row["local_path"])
        waveform = read_mono(source_path)
        if len(waveform) < STRONG_SAMPLES:
            continue
        span = len(waveform) - STRONG_SAMPLES
        fraction = int(
            stable_rank("local-crop", row["source_name"], row["source_relpath"])[:8],
            16,
        ) / 0xFFFFFFFF
        start_sample = round(fraction * span)
        clip = waveform[start_sample : start_sample + STRONG_SAMPLES]
        subtype = {
            "urbansound8k": "urban_environment",
            "target_mic_rerecorded_noncry": "target_microphone_noncry",
            "esc50": "environmental_sound",
        }[row["source_name"]]
        builder.add_waveform(
            clip,
            source_path,
            example_key=(
                "local-negative",
                row["source_name"],
                row["group_id"],
                row["source_relpath"],
                start_sample,
            ),
            bag_id=f"strong:{row['source_name']}:{row['group_id']}:{start_sample}",
            parent_id=f"{row['source_name']}:{row['group_id']}",
            variant_id="canonical",
            group_id=row["group_id"],
            label=0,
            split=row["split"],
            source_name=row["source_name"],
            source_tier=row["source_name"],
            source_partition=row["source_partition"],
            source_relpath=row["source_relpath"],
            domain=row["domain"],
            annotation_type="strong_window",
            negative_subtype=subtype,
            event_labels=subtype,
            view_index=0,
            window_start_s=start_sample / SAMPLE_RATE,
            valid_duration_s=2.0,
            sample_weight=1.0,
            hard_negative=True,
            mining_score=row["mining_score"],
            evaluation_eligible=True,
            license_status="source_specific_noncommercial_or_research_terms",
            provenance_status="local_verified_source",
        )
        if index % 1000 == 0 or index == len(selected):
            print(f"Local negative windows written: {index}/{len(selected)}", flush=True)


def select_external_rows(
    source_name: str,
    rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    if source_name == "desed":
        # The WebDataset train shards have no strong event timestamps. Repartition
        # the labelled eval recordings by YouTube group so domestic Speech can be
        # used for training without leaking a recording into validation or test.
        selected = []
        group_splits: dict[str, str] = {}
        for row in rows:
            copied = dict(row)
            if "-eval-" in row["source_archive"]:
                bucket = int(stable_rank("desed-v2-split", row["group_id"])[:8], 16) % 10
                copied["split"] = "train" if bucket < 6 else "val" if bucket < 8 else "test"
                previous = group_splits.setdefault(row["group_id"], copied["split"])
                if previous != copied["split"]:
                    raise ValueError(f"DESED group split conflict: {row['group_id']}")
            selected.append(copied)
        return selected
    if source_name != "vocalsound":
        return rows
    selected = []
    grouped: defaultdict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["split"], row["category"])].append(row)
    for (split, category), category_rows in grouped.items():
        category_rows.sort(
            key=lambda row: stable_rank(
                "external", source_name, row["group_id"], row["example_id"]
            )
        )
        cap = VOCALSOUND_CATEGORY_CAPS[split].get(category, 0)
        selected.extend(category_rows[:cap])
    return selected


def add_external_catalog(
    builder: DatasetBuilder,
    source_name: str,
    root: Path,
) -> None:
    catalog = root / "catalog.csv"
    if not catalog.is_file():
        raise FileNotFoundError(
            f"{catalog} is missing; run download_hard_negative_sources.py first"
        )
    with catalog.open(newline="", encoding="utf-8") as handle:
        rows = select_external_rows(source_name, list(csv.DictReader(handle)))
    for index, row in enumerate(rows, start=1):
        source_audio = root / row["audio_path"]
        display_name = {
            "vocalsound": "vocalsound",
            "speech_commands": "speech_commands_v2",
            "desed": "desed",
        }[source_name]
        subtype = {
            "vocalsound": f"human_vocalization:{row['category']}",
            "speech_commands": "adult_speech",
            "desed": (
                "domestic_speech"
                if row["category"] == "speech"
                else "domestic_sound"
            ),
        }[source_name]
        builder.add_existing(
            source_audio,
            example_key=(display_name, row["example_id"]),
            bag_id=f"strong:{display_name}:{row['example_id']}",
            parent_id=f"{display_name}:{row['source_recording_id']}",
            variant_id="canonical",
            group_id=row["group_id"],
            label=0,
            split=row["split"],
            source_name=display_name,
            source_tier=display_name,
            source_partition=row["source_archive"],
            source_relpath=row["source_member"],
            domain="public_clean",
            annotation_type="strong_window",
            negative_subtype=subtype,
            event_labels=row["event_labels"],
            view_index=0,
            window_start_s=0.0,
            valid_duration_s=2.0,
            sample_weight=1.0,
            hard_negative=True,
            evaluation_eligible=True,
            license_status=row["license"],
            provenance_status=f"verified_archive_md5:{row['source_archive_md5']}",
            source_sha=row["prepared_sha256"],
            prepared_sha=row["prepared_sha256"],
        )
        if index % 1000 == 0 or index == len(rows):
            print(
                f"{display_name} examples linked: {index}/{len(rows)}",
                flush=True,
            )


def validate_relationships(records: list[dict[str, Any]]) -> None:
    group_splits: defaultdict[str, set[str]] = defaultdict(set)
    source_hash_splits: defaultdict[str, set[str]] = defaultdict(set)
    prepared_hash_labels: defaultdict[str, set[int]] = defaultdict(set)
    prepared_hash_splits: defaultdict[str, set[str]] = defaultdict(set)
    for record in records:
        group_splits[str(record["group_id"])].add(str(record["split"]))
        source_hash_splits[str(record["source_sha256"])].add(str(record["split"]))
        prepared_hash_labels[str(record["prepared_sha256"])].add(int(record["label"]))
        prepared_hash_splits[str(record["prepared_sha256"])].add(str(record["split"]))
    crossing_groups = {
        group: splits for group, splits in group_splits.items() if len(splits) > 1
    }
    crossing_sources = {
        source_hash: splits
        for source_hash, splits in source_hash_splits.items()
        if len(splits) > 1
    }
    conflicting_audio = {
        prepared_hash: labels
        for prepared_hash, labels in prepared_hash_labels.items()
        if len(labels) > 1
    }
    crossing_prepared = {
        prepared_hash: splits
        for prepared_hash, splits in prepared_hash_splits.items()
        if len(splits) > 1
    }
    if (
        crossing_groups
        or crossing_sources
        or crossing_prepared
        or conflicting_audio
    ):
        raise ValueError(
            "Leakage/conflict audit failed: "
            f"groups={len(crossing_groups)}, "
            f"source_hashes={len(crossing_sources)}, "
            f"prepared_hashes={len(crossing_prepared)}, "
            f"label_conflicts={len(conflicting_audio)}"
        )


def resolve_cross_split_prepared_duplicates(builder: DatasetBuilder) -> int:
    by_hash: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in builder.records:
        by_hash[str(record["prepared_sha256"])].append(record)
    split_priority = {"train": 0, "val": 1, "test": 2}
    removed_ids: set[str] = set()
    for records in by_hash.values():
        splits = {str(record["split"]) for record in records}
        if len(splits) <= 1:
            continue
        retained_split = max(splits, key=lambda split: split_priority[split])
        removed_ids.update(
            str(record["example_id"])
            for record in records
            if record["split"] != retained_split
        )
    if not removed_ids:
        return 0
    retained = []
    for record in builder.records:
        if str(record["example_id"]) in removed_ids:
            (builder.output_root / str(record["audio_path"])).unlink(missing_ok=True)
        else:
            retained.append(record)
    builder.records = retained

    weak_by_parent: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in builder.records:
        if record["annotation_type"] == "weak_bag":
            weak_by_parent[str(record["parent_id"])].append(record)
    for records in weak_by_parent.values():
        weight = 1.0 / len(records)
        for record in records:
            record["sample_weight"] = round(weight, 8)
    return len(removed_ids)


def write_outputs(builder: DatasetBuilder) -> dict[str, Any]:
    records = builder.records
    duplicates_removed = resolve_cross_split_prepared_duplicates(builder)
    records = builder.records
    print(
        f"Prepared waveforms removed from lower-priority splits: "
        f"{duplicates_removed}",
        flush=True,
    )
    validate_relationships(records)
    records.sort(
        key=lambda row: (
            row["split"],
            int(row["label"]),
            row["source_name"],
            row["group_id"],
            row["example_id"],
        )
    )
    manifest = builder.output_root / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    bag_keys = {
        (record["bag_id"], record["split"], str(record["label"])) for record in records
    }
    summary = {
        "version": DATASET_VERSION,
        "manifest_rows": len(records),
        "unique_bags": len({record["bag_id"] for record in records}),
        "unique_groups": len({record["group_id"] for record in records}),
        "counts_by_split_label": dict(
            sorted(
                Counter(
                    f"{record['split']}:{record['label']}" for record in records
                ).items()
            )
        ),
        "bag_counts_by_split_label": dict(
            sorted(Counter(f"{split}:{label}" for _, split, label in bag_keys).items())
        ),
        "counts_by_source": dict(
            sorted(
                Counter(
                    f"{record['split']}:{record['label']}:{record['source_name']}"
                    for record in records
                ).items()
            )
        ),
        "counts_by_negative_subtype": dict(
            sorted(
                Counter(
                    record["negative_subtype"]
                    for record in records
                    if not int(record["label"])
                ).items()
            )
        ),
        "construction": {
            "strong_window_duration_s": 2.0,
            "weak_view_duration_s": 5.0,
            "icsd_positive_minimum_overlap_s": 0.5,
            "icsd_background_guard_s": 0.25,
            "infantcry_dbl_excluded": True,
        },
    }
    (builder.output_root / "build_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    card = f"""# Raspberry Pi Binary Cry Dataset v2

This research dataset trains the Raspberry Pi confirmation detector. It fixes the
v1 one-second-padding mismatch by using natural two-second strong windows, matching
the deployed inference duration.

## Main changes

- ICSD positive and negative windows are derived from official event timestamps.
- Windows with ambiguous cry overlap are excluded.
- ICSD weak cry/snoring recordings remain training-only MIL bags.
- VocalSound adds laughter, cough, sigh, sneeze, sniff, and throat-clearing.
- Speech Commands adds speaker-grouped adult speech pairs.
- DESED adds timestamp-selected domestic speech and household sounds.
- UrbanSound8K, target-microphone negatives, and ESC-50 remain represented.
- Donate-a-Cry original/rerecorded variants preserve family grouping.
- InfantCry-DBL remains excluded because its provenance audit did not pass.

## Counts

```json
{json.dumps(summary["counts_by_source"], indent=2, sort_keys=True)}
```

## Evaluation caveat

DESED and EfficientAT both derive from AudioSet-related data. DESED is useful for
hard-negative training and subgroup diagnostics, but it must not be the only basis
for an independent generalization claim. The final field evaluation must use
unseen target-microphone recordings and recording-level event metrics.

Source licences differ. Consult the row-level `license_status` field before
redistributing audio or model artifacts. This is not a medical diagnostic dataset.
"""
    (builder.output_root / "DATASET_CARD.md").write_text(card, encoding="utf-8")
    checksum_paths = [Path(record["audio_path"]) for record in records] + [
        Path("manifest.csv"),
        Path("build_summary.json"),
        Path("DATASET_CARD.md"),
    ]
    known_audio_hashes = {
        str(record["audio_path"]): str(record["prepared_sha256"]) for record in records
    }
    with (builder.output_root / "checksums.sha256").open(
        "w", encoding="utf-8"
    ) as handle:
        for relative in checksum_paths:
            expected = known_audio_hashes.get(relative.as_posix())
            handle.write(
                f"{expected or sha256(builder.output_root / relative)}  "
                f"{relative.as_posix()}\n"
            )
    return summary


def main() -> None:
    model_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets-root", type=Path, help="Source corpus directory. Defaults to ml/datasets."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=model_root / "generated" / DATASET_VERSION,
    )
    parser.add_argument(
        "--prepared-v1-root",
        type=Path,
        default=(
            model_root.parent
            / "raspberry_classification_model"
            / "generated"
            / "yamnet_e1_prepared_v1"
        ),
    )
    parser.add_argument(
        "--v3-manifest",
        type=Path,
        help="ESP32 V3 manifest. Defaults to the prepared V3 dataset under --datasets-root.",
    )
    parser.add_argument(
        "--icsd-root",
        type=Path,
        help="ICSD data directory. Defaults to ICSD/data under --datasets-root.",
    )
    args = parser.parse_args()
    datasets_root = args.datasets_root or DEFAULT_DATASETS_ROOT
    v3_manifest = args.v3_manifest or (
        datasets_root / "esp32_trigger_dataset_fixed_v3_hard_negatives/manifests/manifest.csv"
    )
    if args.output_root.exists() and any(args.output_root.iterdir()):
        raise FileExistsError(
            f"{args.output_root} is not empty; use a new path for a reproducible build"
        )
    donate_manifest = args.prepared_v1_root / "manifest.csv"
    if not donate_manifest.is_file():
        raise FileNotFoundError(donate_manifest)
    args.output_root.mkdir(parents=True, exist_ok=True)
    builder = DatasetBuilder(args.output_root)
    add_local_negatives(builder, v3_manifest, args.datasets_root)
    add_donate(builder, args.prepared_v1_root)
    icsd_root = args.icsd_root or datasets_root / "ICSD" / "data"
    icsd_strong_hashes = add_icsd_strong(builder, icsd_root)
    add_icsd_weak(builder, icsd_root, icsd_strong_hashes)
    add_external_catalog(builder, "vocalsound", datasets_root / "vocalsound_source")
    add_external_catalog(
        builder,
        "speech_commands",
        datasets_root / "speech_commands_v2_source",
    )
    add_external_catalog(builder, "desed", datasets_root / "desed_wds_source")
    summary = write_outputs(builder)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
