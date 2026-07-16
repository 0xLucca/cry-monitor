#!/usr/bin/env python3
"""Create fixed-v3 by adding mined hard negatives to the immutable fixed-v2 data."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from build_fixed_dataset import (
    SAMPLE_RATE,
    build_output_path,
    make_row,
    one_second_window,
    write_pcm16,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-root",
        type=Path,
        default=Path("../datasets/esp32_trigger_dataset_fixed_v2"),
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path(
            "artifacts/fixed_v2_ds_cnn_1s_shuffled/hard_negative_candidates.csv"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("../datasets/esp32_trigger_dataset_fixed_v3_hard_negatives"),
    )
    parser.add_argument("--hard-negative-weight-multiplier", type=float, default=2.0)
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def link_wavs_copy_metadata(source: str, destination: str) -> str:
    if Path(source).suffix.lower() == ".wav":
        os.link(source, destination)
        return destination
    return shutil.copy2(source, destination)


def clone_base_dataset(base_root: Path, output_root: Path, clean: bool) -> None:
    if output_root.exists():
        if not clean:
            raise ValueError(f"Output exists; pass --clean to replace it: {output_root}")
        shutil.rmtree(output_root)
    shutil.copytree(base_root, output_root, copy_function=link_wavs_copy_metadata)


def assign_balanced_hard_negative_weights(
    manifest: pd.DataFrame, hard_negative_multiplier: float
) -> pd.DataFrame:
    output = manifest.copy()
    output["hard_negative"] = output["hard_negative"].fillna(False).astype(bool)
    output["sample_weight"] = 1.0
    train = output["split"].eq("train")
    total_train = int(train.sum())
    for label, label_rows in output[train].groupby("label"):
        sources = sorted(label_rows["source_name"].unique())
        target_source_mass = (total_train / 2.0) / len(sources)
        for source in sources:
            indices = output.index[
                train & output["label"].eq(label) & output["source_name"].eq(source)
            ]
            multipliers = np.where(
                output.loc[indices, "hard_negative"].to_numpy(),
                hard_negative_multiplier,
                1.0,
            )
            output.loc[indices, "sample_weight"] = (
                target_source_mass * multipliers / multipliers.sum()
            )
    return output


def build_dataset(
    base_root: Path,
    candidates_path: Path,
    output_root: Path,
    hard_negative_multiplier: float,
    clean: bool,
) -> dict:
    base_root = base_root.resolve()
    candidates_path = candidates_path.resolve()
    output_root = output_root.resolve()
    clone_base_dataset(base_root, output_root, clean)
    manifest_path = base_root / "manifests/manifest.csv"
    base_manifest = pd.read_csv(manifest_path)
    candidates = pd.read_csv(candidates_path)
    source_rows = {
        path: rows.iloc[0]
        for path, rows in base_manifest.groupby("original_path", sort=False)
    }
    new_rows = []
    audio_cache_path = None
    audio_cache = None
    for index, candidate in enumerate(candidates.itertuples(index=False), start=1):
        original_path = str(candidate.original_path)
        if original_path not in source_rows:
            raise ValueError(f"Candidate source is missing from base manifest: {original_path}")
        source = source_rows[original_path]
        if audio_cache_path != original_path:
            audio_cache, _ = librosa.load(original_path, sr=SAMPLE_RATE, mono=True)
            audio_cache = np.asarray(audio_cache, dtype=np.float32)
            audio_cache_path = original_path
        start_samples = int(round(float(candidate.window_start_s) * SAMPLE_RATE))
        output_path = build_output_path(
            output_root,
            "train",
            "non_cry",
            str(candidate.source_name),
            str(source["source_relpath"]),
            start_samples,
        )
        if output_path.exists():
            raise ValueError(f"Mined window collides with an existing file: {output_path}")
        write_pcm16(output_path, one_second_window(audio_cache, start_samples))
        row = make_row(
            output_path,
            "non_cry",
            "train",
            str(candidate.source_name),
            str(source["domain"]),
            "hard_negative_window",
            str(source["group_id"]),
            str(source["family_id"]),
            str(source["source_partition"]),
            Path(original_path),
            str(source["source_relpath"]),
            start_samples,
            start_samples + SAMPLE_RATE,
            0.0,
        )
        row_dict = row.__dict__.copy()
        row_dict["hard_negative"] = True
        row_dict["mining_score"] = float(candidate.int8_score)
        new_rows.append(row_dict)
        if index % 1000 == 0:
            print(f"Wrote {index}/{len(candidates)} hard-negative windows", flush=True)

    base_manifest["hard_negative"] = False
    base_manifest["mining_score"] = np.nan
    combined = pd.concat([base_manifest, pd.DataFrame(new_rows)], ignore_index=True)
    combined = assign_balanced_hard_negative_weights(combined, hard_negative_multiplier)
    combined = combined.sort_values(
        ["split", "label", "source_name", "filepath"], kind="stable"
    ).reset_index(drop=True)
    output_manifest_path = output_root / "manifests/manifest.csv"
    combined.to_csv(output_manifest_path, index=False)

    split_groups = combined.groupby("group_id")["split"].nunique()
    family_groups = combined.groupby("family_id")["split"].nunique()
    if int((split_groups > 1).sum()) or int((family_groups > 1).sum()):
        raise AssertionError("Hard-negative augmentation introduced split leakage")
    summary = {
        "base_root": str(base_root),
        "candidates_path": str(candidates_path),
        "output_root": str(output_root),
        "base_rows": len(base_manifest),
        "hard_negative_rows": len(new_rows),
        "total_rows": len(combined),
        "hard_negative_weight_multiplier": hard_negative_multiplier,
        "hard_negatives_by_source": pd.DataFrame(new_rows)["source_name"]
        .value_counts()
        .sort_index()
        .to_dict(),
        "counts": {
            f"{split}:{label}": int(count)
            for (split, label), count in combined.groupby(["split", "label"]).size().items()
        },
        "group_split_leaks": int((split_groups > 1).sum()),
        "family_split_leaks": int((family_groups > 1).sum()),
    }
    (output_root / "build_summary_v3.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    args = parse_args()
    summary = build_dataset(
        args.base_root,
        args.candidates,
        args.output_root,
        args.hard_negative_weight_multiplier,
        args.clean,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
