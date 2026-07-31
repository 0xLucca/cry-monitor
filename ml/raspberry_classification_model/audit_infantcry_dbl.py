#!/usr/bin/env python3
"""Audit the local InfantCry-DBL corpus and its overlap with Donate-a-Cry."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DBL_TO_TYPE = {
    "eairh": "belly_pain",
    "eh": "burping",
    "heh": "discomfort",
    "neh": "hungry",
    "owh": "tired",
}
DONATE_REASON_TO_TYPE = {
    "bp": "belly_pain",
    "bu": "burping",
    "ch": "discomfort",
    "dc": "discomfort",
    "hu": "hungry",
    "ti": "tired",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def locate_dataset_root(path: Path) -> Path:
    if (path / "metadata.csv").is_file():
        return path
    candidates = list(path.rglob("metadata.csv"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected exactly one metadata.csv under {path}, found {len(candidates)}"
        )
    return candidates[0].parent


def actual_path_for_row(root: Path, row: dict[str, str]) -> Path:
    tier_dir = "dunstan  337" if row["tier"] == "1" else "1214 Collected Data"
    return root / tier_dir / row["class"] / row["filename"]


def audit(dbl_root: Path, donate_root: Path) -> dict[str, Any]:
    root = locate_dataset_root(dbl_root)
    with (root / "metadata.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    actual_files = sorted(root.rglob("*.wav"))
    row_by_path: dict[Path, dict[str, str]] = {}
    stale_relative_paths: list[str] = []
    missing_files: list[str] = []
    for row in rows:
        declared = root / row["relative_path"]
        actual = actual_path_for_row(root, row)
        if not declared.is_file() and actual.is_file():
            stale_relative_paths.append(row["relative_path"])
        if not actual.is_file():
            missing_files.append(row["relative_path"])
        else:
            row_by_path[actual.resolve()] = row

    hashes: defaultdict[str, list[Path]] = defaultdict(list)
    for path in actual_files:
        hashes[sha256(path)].append(path)

    duplicate_groups = [paths for paths in hashes.values() if len(paths) > 1]
    cross_tier_groups: list[list[str]] = []
    conflicting_label_groups: list[dict[str, Any]] = []
    for paths in duplicate_groups:
        metadata = [row_by_path[path.resolve()] for path in paths]
        if len({row["tier"] for row in metadata}) > 1:
            cross_tier_groups.append([path.relative_to(root).as_posix() for path in paths])
        labels = {row["class"] for row in metadata}
        if len(labels) > 1:
            conflicting_label_groups.append(
                {
                    "sha256": sha256(paths[0]),
                    "files": [path.relative_to(root).as_posix() for path in paths],
                    "labels": sorted(labels),
                }
            )

    donate_hashes: dict[str, Path] = {
        sha256(path): path for path in sorted(donate_root.rglob("*.wav"))
    }
    overlaps: list[dict[str, Any]] = []
    for digest in sorted(set(hashes) & set(donate_hashes)):
        donate_path = donate_hashes[digest]
        donate_type = DONATE_REASON_TO_TYPE[donate_path.stem.rsplit("-", 1)[-1]]
        for dbl_path in hashes[digest]:
            row = row_by_path[dbl_path.resolve()]
            dbl_type = DBL_TO_TYPE[row["class"]]
            overlaps.append(
                {
                    "sha256": digest,
                    "donate_file": donate_path.relative_to(donate_root).as_posix(),
                    "donate_type": donate_type,
                    "dbl_file": dbl_path.relative_to(root).as_posix(),
                    "dbl_type": dbl_type,
                    "same_type": donate_type == dbl_type,
                }
            )

    tier_counts = Counter(row["tier"] for row in rows)
    class_counts = Counter(DBL_TO_TYPE[row["class"]] for row in rows)
    source_counts = Counter(row["source"] for row in rows)
    source_confirmed_counts = Counter(row["source_confirmed"] for row in rows)
    clip_ids_by_tier = {
        tier: len({row["clip_id"] for row in rows if row["tier"] == tier})
        for tier in sorted(tier_counts)
    }

    return {
        "dataset_root_hint": (
            "ml/datasets/infantcry-dbl-v1/.../Datasets (local extracted copy)"
        ),
        "manifest_rows": len(rows),
        "wav_files": len(actual_files),
        "class_counts": dict(sorted(class_counts.items())),
        "tier_counts": dict(sorted(tier_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "source_confirmed_counts": dict(sorted(source_confirmed_counts.items())),
        "unique_clip_ids_all_tiers": len({row["clip_id"] for row in rows}),
        "unique_clip_ids_by_tier": clip_ids_by_tier,
        "metadata_relative_paths_not_matching_archive_case": len(stale_relative_paths),
        "missing_audio_files_after_case_repair": missing_files,
        "unique_sha256_hashes": len(hashes),
        "exact_duplicate_groups": len(duplicate_groups),
        "exact_duplicate_files_beyond_first": sum(
            len(paths) - 1 for paths in duplicate_groups
        ),
        "cross_tier_duplicate_groups": len(cross_tier_groups),
        "conflicting_label_duplicate_groups": conflicting_label_groups,
        "exact_donateacry_overlaps": overlaps,
        "exact_donateacry_overlap_count": len(overlaps),
        "exact_donateacry_overlap_label_conflicts": sum(
            not overlap["same_type"] for overlap in overlaps
        ),
        "training_policy": {
            "default_type_supervision": False,
            "binary_cry_supervision_after_deduplication": True,
            "research_only_type_ablation": (
                "Allowed only after excluding duplicate-label conflicts and Donate-a-Cry "
                "overlaps; never use these rows for validation or product claims."
            ),
            "reason": (
                "Per-file Tier-2 provenance is unconfirmed, infant IDs are not proven, "
                "exact duplicates cross tiers, and exact audio has conflicting type labels."
            ),
        },
    }


def default_paths() -> tuple[Path, Path]:
    datasets = Path(__file__).resolve().parents[1] / "datasets"
    return (
        datasets / "infantcry-dbl-v1",
        datasets
        / "donateacry-corpus"
        / "donateacry_corpus_cleaned_and_updated_data",
    )


def main() -> None:
    default_dbl, default_donate = default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dbl-root", type=Path, default=default_dbl)
    parser.add_argument("--donate-root", type=Path, default=default_donate)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    serialized = json.dumps(
        audit(args.dbl_root, args.donate_root), indent=2, sort_keys=True
    ) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
