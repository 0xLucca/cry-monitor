#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import yaml


SPLITS = ("train", "val", "test")
LABELS = ("cry", "non_cry")
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_MONO = True
DEFAULT_SUBTYPE = "PCM_16"


@dataclass(frozen=True)
class SourceSpec:
    name: str
    label: str
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "Build a merged train/val/test dataset from source folders with per-source deterministic splits"
    )
    parser.add_argument("--config", required=True, help="Path to the YAML config file.")
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete the output root before building.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print every processed file.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately on the first file processing error.",
    )
    parser.add_argument(
        "--summary-path",
        default="",
        help="Optional override for the JSON summary output path.",
    )
    parser.add_argument(
        "--manifest-path",
        default="",
        help="Optional override for the manifest CSV output path.",
    )
    return parser.parse_args()


def sanitize_name(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return normalized or "sample"


def normalize_waveform(audio: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.0:
        audio = audio / peak
        audio = np.clip(audio * 0.99, -0.99, 0.99)
    return audio.astype(np.float32, copy=False)


def normalize_wav(input_path: Path, output_path: Path, sample_rate: int, mono: bool, subtype: str) -> None:
    audio, _ = librosa.load(str(input_path), sr=sample_rate, mono=mono)
    audio = normalize_waveform(audio)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), audio, sample_rate, subtype=subtype)


def deterministic_seed(global_seed: int, source_name: str) -> int:
    digest = hashlib.md5(f"{global_seed}:{source_name}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def allocate_largest_remainder(total: int, ratios: dict[str, float]) -> dict[str, int]:
    counts = {split: 0 for split in SPLITS}
    if total <= 0:
        return counts

    positive_ratios = {split: ratio for split, ratio in ratios.items() if ratio > 0.0}
    if not positive_ratios:
        raise ValueError("At least one split ratio must be greater than zero.")

    ratio_sum = sum(positive_ratios.values())
    exact_values = {
        split: total * (positive_ratios[split] / ratio_sum)
        for split in positive_ratios
    }
    base_counts = {split: math.floor(value) for split, value in exact_values.items()}
    assigned = sum(base_counts.values())
    remainders = {
        split: exact_values[split] - base_counts[split]
        for split in positive_ratios
    }
    order = sorted(
        positive_ratios,
        key=lambda split: (-remainders[split], SPLITS.index(split)),
    )

    for split, count in base_counts.items():
        counts[split] = count

    for index in range(total - assigned):
        counts[order[index]] += 1

    return counts


def allocate_split_counts(total: int, ratios: dict[str, float]) -> dict[str, int]:
    positive_splits = [split for split in SPLITS if ratios[split] > 0.0]
    if total >= len(positive_splits) and len(positive_splits) >= 3:
        counts = {split: 0 for split in SPLITS}
        for split in positive_splits:
            counts[split] = 1
        remaining = total - len(positive_splits)
        extra = allocate_largest_remainder(remaining, ratios)
        for split in SPLITS:
            counts[split] += extra[split]
        return counts
    return allocate_largest_remainder(total, ratios)


def build_output_name(source_name: str, relative_path: Path) -> str:
    stem = sanitize_name(relative_path.with_suffix("").as_posix())
    source_slug = sanitize_name(source_name)
    digest = hashlib.md5(
        f"{source_name}:{relative_path.as_posix()}".encode("utf-8")
    ).hexdigest()[:10]
    return f"{source_slug}_{stem}_{digest}.wav"


def ensure_output_root(output_root: Path, clean: bool) -> None:
    if output_root.exists() and clean:
        shutil.rmtree(output_root)

    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(
            f"Output root must be empty unless --clean is used: {output_root}"
        )

    output_root.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        for label in LABELS:
            (output_root / split / label).mkdir(parents=True, exist_ok=True)


def validate_config(raw_config: dict[str, Any]) -> tuple[dict[str, Any], list[SourceSpec]]:
    if not isinstance(raw_config, dict):
        raise ValueError("Config must be a YAML mapping.")

    seed = raw_config.get("seed")
    if not isinstance(seed, int):
        raise ValueError("Config field 'seed' must be an integer.")

    raw_ratios = raw_config.get("ratios")
    if not isinstance(raw_ratios, dict):
        raise ValueError("Config field 'ratios' must be a mapping.")

    ratios: dict[str, float] = {}
    for split in SPLITS:
        if split not in raw_ratios:
            raise ValueError(f"Missing split ratio: {split}")
        ratio = float(raw_ratios[split])
        if ratio < 0.0:
            raise ValueError(f"Split ratio must be non-negative: {split}={ratio}")
        ratios[split] = ratio

    total_ratio = sum(ratios.values())
    if abs(total_ratio - 1.0) > 1e-9:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    raw_audio = raw_config.get("audio", {})
    if raw_audio is None:
        raw_audio = {}
    if not isinstance(raw_audio, dict):
        raise ValueError("Config field 'audio' must be a mapping.")

    sample_rate = int(raw_audio.get("sample_rate", DEFAULT_SAMPLE_RATE))
    mono = bool(raw_audio.get("mono", DEFAULT_MONO))
    subtype = str(raw_audio.get("subtype", DEFAULT_SUBTYPE))
    if sample_rate <= 0:
        raise ValueError(f"Audio sample_rate must be positive, got {sample_rate}")
    if not mono:
        raise ValueError("This workflow only supports mono output. Set audio.mono to true.")
    if not subtype:
        raise ValueError("Audio subtype must be a non-empty string.")

    output_root_value = raw_config.get("output_root")
    if not output_root_value:
        raise ValueError("Config field 'output_root' is required.")
    output_root = Path(output_root_value).expanduser().resolve()

    raw_sources = raw_config.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("Config field 'sources' must be a non-empty list.")

    sources: list[SourceSpec] = []
    seen_names: set[str] = set()
    for index, item in enumerate(raw_sources):
        if not isinstance(item, dict):
            raise ValueError(f"Source entry at index {index} must be a mapping.")

        name = str(item.get("name", "")).strip()
        label = str(item.get("label", "")).strip()
        path_value = item.get("path")

        if not name:
            raise ValueError(f"Source entry at index {index} is missing 'name'.")
        if name in seen_names:
            raise ValueError(f"Duplicate source name: {name}")
        if label not in LABELS:
            raise ValueError(f"Unsupported label for source {name}: {label}")
        if not path_value:
            raise ValueError(f"Source entry {name} is missing 'path'.")

        source_path = Path(path_value).expanduser().resolve()
        if not source_path.exists():
            raise FileNotFoundError(f"Missing source path for {name}: {source_path}")
        if not source_path.is_dir():
            raise ValueError(f"Source path must be a directory for {name}: {source_path}")

        seen_names.add(name)
        sources.append(SourceSpec(name=name, label=label, path=source_path))

    config = {
        "seed": seed,
        "ratios": ratios,
        "audio": {
            "sample_rate": sample_rate,
            "mono": mono,
            "subtype": subtype,
        },
        "output_root": output_root,
    }
    return config, sources


def load_builder_config(config_path: Path) -> tuple[dict[str, Any], list[SourceSpec], dict[str, Any]]:
    raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    validated_config, sources = validate_config(raw_config)
    return validated_config, sources, raw_config


def discover_wavs(source: SourceSpec) -> list[Path]:
    wav_paths = sorted(path.resolve() for path in source.path.rglob("*.wav"))
    if not wav_paths:
        raise ValueError(f"No WAV files found under {source.path} for source {source.name}")
    return wav_paths


def assign_splits(
    wav_paths: list[Path],
    source: SourceSpec,
    seed: int,
    ratios: dict[str, float],
) -> dict[str, list[Path]]:
    relative_sorted = sorted(
        wav_paths,
        key=lambda path: path.relative_to(source.path).as_posix().lower(),
    )
    shuffled = list(relative_sorted)
    randomizer = random.Random(deterministic_seed(seed, source.name))
    randomizer.shuffle(shuffled)

    split_counts = allocate_split_counts(len(shuffled), ratios)
    assignments = {split: [] for split in SPLITS}

    cursor = 0
    for split in SPLITS:
        count = split_counts[split]
        assignments[split] = shuffled[cursor:cursor + count]
        cursor += count

    return assignments


def build_config_snapshot(
    config: dict[str, Any],
    sources: list[SourceSpec],
    manifest_path: Path,
    summary_path: Path,
) -> dict[str, Any]:
    return {
        "seed": config["seed"],
        "ratios": dict(config["ratios"]),
        "audio": dict(config["audio"]),
        "output_root": str(config["output_root"]),
        "manifest_path": str(manifest_path),
        "summary_path": str(summary_path),
        "sources": [
            {
                "name": source.name,
                "label": source.label,
                "path": str(source.path),
            }
            for source in sources
        ],
    }


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    config, sources, _raw_config = load_builder_config(config_path)

    output_root = config["output_root"]
    manifest_path = (
        Path(args.manifest_path).expanduser().resolve()
        if args.manifest_path
        else output_root / "manifests" / "manifest.csv"
    )
    summary_path = (
        Path(args.summary_path).expanduser().resolve()
        if args.summary_path
        else output_root / "build_summary.json"
    )
    source_summary_path = manifest_path.parent / "source_summary.csv"

    ensure_output_root(output_root, clean=args.clean)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    source_summary_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    counts_by_split_and_label = {
        split: {label: 0 for label in LABELS}
        for split in SPLITS
    }

    sample_rate = int(config["audio"]["sample_rate"])
    mono = bool(config["audio"]["mono"])
    subtype = str(config["audio"]["subtype"])

    discovered_total = 0
    written_total = 0

    for source in sources:
        wav_paths = discover_wavs(source)
        discovered_total += len(wav_paths)
        assignments = assign_splits(
            wav_paths=wav_paths,
            source=source,
            seed=int(config["seed"]),
            ratios=config["ratios"],
        )

        assigned_counts = {split: len(assignments[split]) for split in SPLITS}
        written_counts = {split: 0 for split in SPLITS}
        failed_count = 0

        print(
            f"Processing {source.name}: discovered={len(wav_paths)} "
            f"train={assigned_counts['train']} val={assigned_counts['val']} test={assigned_counts['test']}"
        )

        for split in SPLITS:
            for wav_path in assignments[split]:
                relative_path = wav_path.relative_to(source.path)
                output_filename = build_output_name(source.name, relative_path)
                output_path = output_root / split / source.label / output_filename

                try:
                    normalize_wav(
                        input_path=wav_path,
                        output_path=output_path,
                        sample_rate=sample_rate,
                        mono=mono,
                        subtype=subtype,
                    )
                except Exception as exc:  # noqa: BLE001
                    failed_count += 1
                    error_entry = {
                        "source_name": source.name,
                        "label": source.label,
                        "split": split,
                        "original_path": str(wav_path),
                        "error": str(exc),
                    }
                    errors.append(error_entry)
                    if args.verbose:
                        print(f"  [error] {wav_path}: {exc}")
                    if args.fail_fast:
                        raise RuntimeError(
                            f"Failed processing {wav_path} from source {source.name}: {exc}"
                        ) from exc
                    continue

                written_total += 1
                written_counts[split] += 1
                counts_by_split_and_label[split][source.label] += 1
                manifest_rows.append(
                    {
                        "filepath": str(output_path.resolve()),
                        "label": source.label,
                        "split": split,
                        "source_name": source.name,
                        "source_root": str(source.path),
                        "source_relpath": relative_path.as_posix(),
                        "original_path": str(wav_path),
                        "output_filename": output_filename,
                    }
                )
                if args.verbose:
                    print(f"  [wrote] {output_path}")

        source_summary_rows.append(
            {
                "source_name": source.name,
                "label": source.label,
                "source_root": str(source.path),
                "discovered_count": len(wav_paths),
                "assigned_train": assigned_counts["train"],
                "assigned_val": assigned_counts["val"],
                "assigned_test": assigned_counts["test"],
                "written_train": written_counts["train"],
                "written_val": written_counts["val"],
                "written_test": written_counts["test"],
                "written_total": sum(written_counts.values()),
                "failed_count": failed_count,
            }
        )

    if not manifest_rows:
        raise ValueError("No WAV files were successfully written to the output dataset.")

    manifest_fieldnames = [
        "filepath",
        "label",
        "split",
        "source_name",
        "source_root",
        "source_relpath",
        "original_path",
        "output_filename",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    source_summary_fieldnames = [
        "source_name",
        "label",
        "source_root",
        "discovered_count",
        "assigned_train",
        "assigned_val",
        "assigned_test",
        "written_train",
        "written_val",
        "written_test",
        "written_total",
        "failed_count",
    ]
    with source_summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=source_summary_fieldnames)
        writer.writeheader()
        writer.writerows(source_summary_rows)

    config_snapshot = build_config_snapshot(config, sources, manifest_path, summary_path)
    snapshot_path = output_root / "config_snapshot.yaml"
    snapshot_path.write_text(
        yaml.safe_dump(config_snapshot, sort_keys=False),
        encoding="utf-8",
    )

    summary = {
        "config_path": str(config_path),
        "output_root": str(output_root),
        "manifest_path": str(manifest_path),
        "source_summary_path": str(source_summary_path),
        "config_snapshot_path": str(snapshot_path),
        "seed": int(config["seed"]),
        "ratios": dict(config["ratios"]),
        "audio": dict(config["audio"]),
        "discovered_total": discovered_total,
        "written_total": written_total,
        "failed_total": len(errors),
        "counts_by_split_and_label": counts_by_split_and_label,
        "source_summaries": source_summary_rows,
        "errors": errors,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote manifest: {manifest_path}")
    print(f"Wrote source summary: {source_summary_path}")
    print(f"Wrote config snapshot: {snapshot_path}")
    print(json.dumps(counts_by_split_and_label, indent=2))
    if errors:
        print(f"Completed with {len(errors)} file errors.")
    else:
        print("Completed without file errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
