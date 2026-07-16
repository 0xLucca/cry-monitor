#!/usr/bin/env python3
"""Score complete negative training recordings and select hard-negative windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from evaluate_streaming import Recording, score_recordings, stable_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("artifacts/fixed_v2_ds_cnn_1s_shuffled"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("../datasets/esp32_trigger_dataset_fixed_v2/manifests/manifest.csv"),
    )
    parser.add_argument("--minimum-score", type=float, default=0.50)
    parser.add_argument("--minimum-rms", type=float, default=0.0002)
    parser.add_argument("--maximum-per-recording", type=int, default=3)
    parser.add_argument("--minimum-separation-s", type=float, default=0.50)
    parser.add_argument("--inference-batch-size", type=int, default=1024)
    parser.add_argument("--limit-recordings", type=int, default=0)
    parser.add_argument("--force-rescore", action="store_true")
    return parser.parse_args()


def build_negative_recordings(manifest: pd.DataFrame) -> list[Recording]:
    train = manifest[manifest["split"].eq("train")]
    recordings = []
    for original_path, rows in train.groupby("original_path", sort=True):
        if set(rows["label"]) != {"non_cry"}:
            continue
        source_names = set(rows["source_name"])
        # Background rows can come from a recording containing a short annotated
        # cry. Mine only recordings whose source is unambiguously negative.
        if "icsd_cry_background" in source_names:
            continue
        first = rows.iloc[0]
        recordings.append(
            Recording(
                recording_id=stable_id(str(original_path)),
                split="train",
                source_name=sorted(source_names)[0],
                domain=str(first["domain"]),
                group_id=str(first["group_id"]),
                original_path=str(original_path),
                positive_kind="negative",
                events=(),
            )
        )
    missing = [recording.original_path for recording in recordings if not Path(recording.original_path).exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} source recordings; first: {missing[0]}")
    return recordings


def select_hard_negatives(
    windows: pd.DataFrame,
    manifest: pd.DataFrame,
    minimum_score: float,
    minimum_rms: float,
    maximum_per_recording: int,
    minimum_separation_s: float,
) -> pd.DataFrame:
    existing = manifest[
        manifest["split"].eq("train")
        & manifest["label"].eq("non_cry")
        & manifest["window_start_s"].notna()
    ][["original_path", "window_start_s"]].copy()
    existing["window_start_key"] = existing["window_start_s"].round(6)
    existing_keys = set(zip(existing["original_path"], existing["window_start_key"]))
    candidates = windows[
        windows["int8_score"].ge(minimum_score)
        & windows["window_rms"].ge(minimum_rms)
    ].copy()
    selected_rows = []
    for _, group in candidates.groupby("recording_id", sort=False):
        chosen_starts: list[float] = []
        for row in group.sort_values("int8_score", ascending=False).itertuples(index=False):
            start = float(row.window_start_s)
            key = (str(row.original_path), round(start, 6))
            if key in existing_keys:
                continue
            if any(abs(start - prior) < minimum_separation_s for prior in chosen_starts):
                continue
            selected_rows.append(row._asdict())
            chosen_starts.append(start)
            if len(chosen_starts) >= maximum_per_recording:
                break
    if not selected_rows:
        return pd.DataFrame(columns=windows.columns)
    return pd.DataFrame(selected_rows).sort_values(
        ["source_name", "recording_id", "int8_score"], ascending=[True, True, False]
    )


def main() -> None:
    args = parse_args()
    artifact_dir = args.artifact_dir.resolve()
    manifest_path = args.manifest.resolve()
    manifest = pd.read_csv(manifest_path)
    recordings = build_negative_recordings(manifest)
    if args.limit_recordings:
        recordings = recordings[: args.limit_recordings]
    suffix = "_limited" if args.limit_recordings else ""
    scores_path = artifact_dir / f"training_negative_window_scores{suffix}.csv"
    recording_path = artifact_dir / f"training_negative_recordings{suffix}.csv"
    config = yaml.safe_load((artifact_dir / "resolved_config.yaml").read_text())
    print(f"Pure negative training recordings: {len(recordings)}", flush=True)

    if args.force_rescore or not scores_path.exists() or not recording_path.exists():
        windows, recording_frame = score_recordings(
            recordings,
            artifact_dir,
            config,
            inference_batch_size=args.inference_batch_size,
        )
        recording_paths = {recording.recording_id: recording.original_path for recording in recordings}
        windows["original_path"] = windows["recording_id"].map(recording_paths)
        windows.to_csv(scores_path, index=False)
        recording_frame.to_csv(recording_path, index=False)
    else:
        windows = pd.read_csv(scores_path)
        print(f"Reusing {len(windows)} saved training-negative scores", flush=True)

    selected = select_hard_negatives(
        windows,
        manifest,
        minimum_score=args.minimum_score,
        minimum_rms=args.minimum_rms,
        maximum_per_recording=args.maximum_per_recording,
        minimum_separation_s=args.minimum_separation_s,
    )
    selected_path = artifact_dir / f"hard_negative_candidates{suffix}.csv"
    selected.to_csv(selected_path, index=False)
    summary = {
        "negative_recordings_scored": len(recordings),
        "windows_scored": len(windows),
        "minimum_score": args.minimum_score,
        "minimum_rms": args.minimum_rms,
        "maximum_per_recording": args.maximum_per_recording,
        "minimum_separation_s": args.minimum_separation_s,
        "selected_windows": len(selected),
        "selected_recordings": int(selected["recording_id"].nunique()) if len(selected) else 0,
        "selected_by_source": selected["source_name"].value_counts().sort_index().to_dict(),
    }
    (artifact_dir / f"hard_negative_mining_summary{suffix}.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))
    print(f"Saved candidates: {selected_path}")


if __name__ == "__main__":
    main()
