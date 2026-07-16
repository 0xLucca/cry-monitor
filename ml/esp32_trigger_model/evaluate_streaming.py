#!/usr/bin/env python3
"""Evaluate the fixed-v2 model on complete recordings as a streaming trigger."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import librosa
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml

from esp32_trigger.data import _build_log_mel_fn, _extract_windows


SAMPLE_RATE = 16_000
WINDOW_SECONDS = 1.0
HOP_SECONDS = 0.25
REFRACTORY_SECONDS = 4.0
MIN_EVENT_OVERLAP_SECONDS = 0.25
EPISODE_MERGE_GAP_SECONDS = 1.0


@dataclass(frozen=True)
class Recording:
    recording_id: str
    split: str
    source_name: str
    domain: str
    group_id: str
    original_path: str
    positive_kind: str
    events: tuple[tuple[float, float], ...]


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
    parser.add_argument(
        "--icsd-root",
        type=Path,
        default=Path("../datasets/ICSD"),
    )
    parser.add_argument("--splits", nargs="+", choices=("val", "test"), default=("val", "test"))
    parser.add_argument("--limit-recordings", type=int, default=0)
    parser.add_argument("--inference-batch-size", type=int, default=1024)
    parser.add_argument("--force-rescore", action="store_true")
    return parser.parse_args()


def stable_id(path: str) -> str:
    return hashlib.sha256(path.encode("utf-8")).hexdigest()[:16]


def merge_intervals(
    intervals: Iterable[tuple[float, float]], max_gap: float = 0.0
) -> tuple[tuple[float, float], ...]:
    ordered = sorted((float(start), float(end)) for start, end in intervals if end > start)
    merged: list[list[float]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1] + max_gap:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return tuple((start, end) for start, end in merged)


def load_icsd_annotations(icsd_root: Path) -> dict[tuple[str, str], tuple[tuple[float, float], ...]]:
    metadata_paths = {
        "validation/strong_val": icsd_root / "data/metadata/validation/strong_val.tsv",
        "test/real_strong_test": icsd_root / "data/metadata/test/real_strong_test.tsv",
        "test/synth_strong_test": icsd_root / "data/metadata/test/synth_strong_test.tsv",
    }
    annotations: dict[tuple[str, str], tuple[tuple[float, float], ...]] = {}
    for partition, path in metadata_paths.items():
        grouped: dict[str, list[tuple[float, float]]] = {}
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if row["event_label"].strip().lower() == "infantcry":
                    grouped.setdefault(row["filename"], []).append(
                        (float(row["onset"]), float(row["offset"]))
                    )
        for filename, events in grouped.items():
            annotations[(partition, filename)] = merge_intervals(events)
    return annotations


def build_recordings(
    manifest_path: Path,
    icsd_root: Path,
    splits: Iterable[str],
    limit_recordings: int = 0,
) -> list[Recording]:
    manifest = pd.read_csv(manifest_path)
    manifest = manifest[manifest["split"].isin(splits)]
    annotations = load_icsd_annotations(icsd_root)
    recordings = []
    for original_path, rows in manifest.groupby("original_path", sort=True):
        source_names = set(rows["source_name"])
        first = rows.iloc[0]
        if "icsd_strong_cry" in source_names or "icsd_cry_background" in source_names:
            source_name = "icsd_strong_cry"
            partition = str(first["source_partition"])
            events = annotations.get((partition, Path(original_path).name), ())
            positive_kind = "annotated" if events else "negative"
            if "icsd_strong_cry" in source_names and not events:
                raise ValueError(f"No cry annotations found for {original_path}")
        elif source_names.intersection({"donateacry_original", "donateacry_rerecorded"}):
            source_name = sorted(source_names)[0]
            positive_kind = "weak_recording"
            events = ()
        else:
            source_name = sorted(source_names)[0]
            positive_kind = "negative"
            events = ()
        recordings.append(
            Recording(
                recording_id=stable_id(str(original_path)),
                split=str(first["split"]),
                source_name=source_name,
                domain=str(first["domain"]),
                group_id=str(first["group_id"]),
                original_path=str(original_path),
                positive_kind=positive_kind,
                events=tuple(events),
            )
        )
    if limit_recordings:
        recordings = recordings[:limit_recordings]
    missing = [recording.original_path for recording in recordings if not Path(recording.original_path).exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} source recordings; first: {missing[0]}")
    return recordings


def pcm16_round_trip(audio: np.ndarray) -> np.ndarray:
    pcm = np.clip(np.rint(np.clip(audio, -1.0, 1.0) * 32768.0), -32768, 32767).astype(np.int16)
    return pcm.astype(np.float32) / 32768.0


def extract_recording_features(
    recording: Recording, config: dict, to_log_mel
) -> tuple[pd.DataFrame, np.ndarray, float]:
    audio, _ = librosa.load(recording.original_path, sr=SAMPLE_RATE, mono=True)
    audio = pcm16_round_trip(np.asarray(audio, dtype=np.float32))
    duration = len(audio) / SAMPLE_RATE
    windows = _extract_windows(
        tf.convert_to_tensor(audio),
        target_samples=SAMPLE_RATE,
        hop_samples=int(HOP_SECONDS * SAMPLE_RATE),
    )
    feature_shape = (98, int(config["data"]["num_mel_bins"]), 1)
    features = tf.map_fn(
        to_log_mel,
        windows,
        fn_output_signature=tf.TensorSpec(shape=feature_shape, dtype=tf.float32),
    ).numpy()
    final_start_samples = max(0, len(audio) - SAMPLE_RATE)
    hop_samples = int(HOP_SECONDS * SAMPLE_RATE)
    starts_samples = list(range(0, final_start_samples + 1, hop_samples))
    if starts_samples[-1] != final_start_samples:
        starts_samples.append(final_start_samples)
    starts = np.asarray(starts_samples, dtype=np.float64) / SAMPLE_RATE
    if len(starts) != len(features):
        raise AssertionError((recording.original_path, len(starts), len(features), duration))
    rms = np.sqrt(np.mean(np.square(windows.numpy()), axis=1))
    metadata = pd.DataFrame(
        {
            "recording_id": recording.recording_id,
            "split": recording.split,
            "source_name": recording.source_name,
            "domain": recording.domain,
            "positive_kind": recording.positive_kind,
            "window_index": np.arange(len(starts)),
            "window_start_s": starts,
            "window_end_s": np.minimum(np.asarray(starts) + WINDOW_SECONDS, duration),
            "window_rms": rms,
        }
    )
    return metadata, features, duration


class Int8Runner:
    def __init__(self, model_path: Path, batch_size: int = 128):
        self.model_path = model_path
        self.batch_size = batch_size

    def predict(self, features: np.ndarray) -> np.ndarray:
        outputs = []
        for start in range(0, len(features), self.batch_size):
            batch = features[start : start + self.batch_size]
            interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
            input_detail = interpreter.get_input_details()[0]
            interpreter.resize_tensor_input(input_detail["index"], batch.shape, strict=False)
            interpreter.allocate_tensors()
            input_detail = interpreter.get_input_details()[0]
            output_detail = interpreter.get_output_details()[0]
            input_scale, input_zero_point = input_detail["quantization"]
            quantized = np.clip(
                np.rint(batch / input_scale + input_zero_point), -128, 127
            ).astype(np.int8)
            interpreter.set_tensor(input_detail["index"], quantized)
            interpreter.invoke()
            output = interpreter.get_tensor(output_detail["index"]).reshape(-1)
            output_scale, output_zero_point = output_detail["quantization"]
            outputs.append((output.astype(np.float32) - output_zero_point) * output_scale)
        return np.concatenate(outputs)


def score_recordings(
    recordings: list[Recording],
    artifact_dir: Path,
    config: dict,
    inference_batch_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model = tf.keras.models.load_model(artifact_dir / "best_model.keras")
    int8_runner = Int8Runner(artifact_dir / "cry_trigger_int8.tflite")
    to_log_mel = _build_log_mel_fn(config)
    score_parts = []
    recording_rows = []
    pending_metadata = []
    pending_features = []
    pending_count = 0

    def flush() -> None:
        nonlocal pending_count
        if not pending_features:
            return
        features = np.concatenate(pending_features, axis=0)
        metadata = pd.concat(pending_metadata, ignore_index=True)
        metadata["keras_score"] = model.predict(features, batch_size=256, verbose=0).reshape(-1)
        metadata["int8_score"] = int8_runner.predict(features)
        score_parts.append(metadata)
        pending_metadata.clear()
        pending_features.clear()
        pending_count = 0

    for index, recording in enumerate(recordings, start=1):
        metadata, features, duration = extract_recording_features(recording, config, to_log_mel)
        recording_rows.append(
            {
                "recording_id": recording.recording_id,
                "split": recording.split,
                "source_name": recording.source_name,
                "domain": recording.domain,
                "group_id": recording.group_id,
                "positive_kind": recording.positive_kind,
                "original_path": recording.original_path,
                "duration_s": duration,
                "events_json": json.dumps(recording.events),
            }
        )
        pending_metadata.append(metadata)
        pending_features.append(features)
        pending_count += len(features)
        if pending_count >= inference_batch_size:
            flush()
        if index % 250 == 0:
            print(f"Prepared {index}/{len(recordings)} recordings", flush=True)
    flush()
    return pd.concat(score_parts, ignore_index=True), pd.DataFrame(recording_rows)


def candidate_mask(
    scores: np.ndarray,
    threshold: float,
    policy: str,
    gate_mask: np.ndarray | None = None,
) -> np.ndarray:
    above = scores >= threshold
    if gate_mask is not None:
        above &= gate_mask
    if policy == "single":
        return above
    if policy == "consecutive2":
        return above & np.r_[False, above[:-1]]
    if policy == "two_of_three":
        count = np.convolve(above.astype(np.int8), np.ones(3, dtype=np.int8), mode="full")[: len(above)]
        return count >= 2
    raise ValueError(f"Unsupported trigger policy: {policy}")


def apply_refractory(
    window_end_s: np.ndarray,
    candidates: np.ndarray,
    refractory_s: float = REFRACTORY_SECONDS,
) -> np.ndarray:
    selected = []
    last_trigger = -np.inf
    for index in np.flatnonzero(candidates):
        trigger_time = float(window_end_s[index])
        if trigger_time - last_trigger >= refractory_s:
            selected.append(index)
            last_trigger = trigger_time
    return np.asarray(selected, dtype=np.int32)


def event_overlap(window_start: float, window_end: float, event: tuple[float, float]) -> float:
    return max(0.0, min(window_end, event[1]) - max(window_start, event[0]))


def detected_events(
    events: Iterable[tuple[float, float]],
    trigger_starts: np.ndarray,
    trigger_ends: np.ndarray,
) -> tuple[int, list[float]]:
    detected = 0
    latencies = []
    for event in events:
        matches = [
            index
            for index, (start, end) in enumerate(zip(trigger_starts, trigger_ends))
            if event_overlap(float(start), float(end), event) >= MIN_EVENT_OVERLAP_SECONDS
        ]
        if matches:
            detected += 1
            latencies.append(max(0.0, float(trigger_ends[matches[0]]) - event[0]))
    return detected, latencies


def evaluate_policy(
    windows: pd.DataFrame,
    recordings: pd.DataFrame,
    score_column: str,
    threshold: float,
    policy: str,
    min_window_rms: float = 0.0,
) -> dict[str, float | int | str]:
    total_events = 0
    hit_events = 0
    total_episodes = 0
    hit_episodes = 0
    weak_recordings = 0
    hit_weak_recordings = 0
    target_weak_recordings = 0
    hit_target_weak_recordings = 0
    positive_recordings = 0
    hit_positive_recordings = 0
    negative_duration_s = 0.0
    false_uploads = 0
    target_negative_duration_s = 0.0
    target_false_uploads = 0
    latencies = []
    window_groups = {key: value for key, value in windows.groupby("recording_id", sort=False)}

    for row in recordings.itertuples(index=False):
        group = window_groups[row.recording_id]
        gate_mask = group["window_rms"].to_numpy() >= min_window_rms
        candidates = candidate_mask(
            group[score_column].to_numpy(), threshold, policy, gate_mask=gate_mask
        )
        trigger_indices = apply_refractory(group["window_end_s"].to_numpy(), candidates)
        trigger_starts = group["window_start_s"].to_numpy()[trigger_indices]
        trigger_ends = group["window_end_s"].to_numpy()[trigger_indices]
        if row.positive_kind == "negative":
            negative_duration_s += row.duration_s
            false_uploads += len(trigger_indices)
            if row.domain == "target_microphone_rerecorded":
                target_negative_duration_s += row.duration_s
                target_false_uploads += len(trigger_indices)
            continue

        positive_recordings += 1
        if len(trigger_indices):
            hit_positive_recordings += 1
        if row.positive_kind == "weak_recording":
            weak_recordings += 1
            if len(trigger_indices):
                hit_weak_recordings += 1
            if row.domain == "target_microphone_rerecorded":
                target_weak_recordings += 1
                if len(trigger_indices):
                    hit_target_weak_recordings += 1
            continue

        events = tuple(tuple(item) for item in json.loads(row.events_json))
        episodes = merge_intervals(events, max_gap=EPISODE_MERGE_GAP_SECONDS)
        event_hits, event_latencies = detected_events(events, trigger_starts, trigger_ends)
        episode_hits, episode_latencies = detected_events(episodes, trigger_starts, trigger_ends)
        total_events += len(events)
        hit_events += event_hits
        total_episodes += len(episodes)
        hit_episodes += episode_hits
        latencies.extend(episode_latencies)

    divide = lambda numerator, denominator: numerator / denominator if denominator else np.nan
    negative_hours = negative_duration_s / 3600.0
    target_negative_hours = target_negative_duration_s / 3600.0
    return {
        "score_backend": score_column,
        "policy": policy,
        "threshold": float(threshold),
        "min_window_rms": float(min_window_rms),
        "event_recall": divide(hit_events, total_events),
        "episode_recall": divide(hit_episodes, total_episodes),
        "weak_recording_recall": divide(hit_weak_recordings, weak_recordings),
        "target_mic_positive_recording_recall": divide(
            hit_target_weak_recordings, target_weak_recordings
        ),
        "positive_recording_recall": divide(hit_positive_recordings, positive_recordings),
        "false_uploads_per_hour": divide(false_uploads, negative_hours),
        "target_mic_false_uploads_per_hour": divide(target_false_uploads, target_negative_hours),
        "false_uploads": false_uploads,
        "negative_hours": negative_hours,
        "target_mic_false_uploads": target_false_uploads,
        "target_mic_negative_hours": target_negative_hours,
        "median_episode_latency_s": float(np.median(latencies)) if latencies else np.nan,
        "p95_episode_latency_s": float(np.quantile(latencies, 0.95)) if latencies else np.nan,
        "events": total_events,
        "episodes": total_episodes,
        "weak_positive_recordings": weak_recordings,
        "target_mic_positive_recordings": target_weak_recordings,
    }


def evaluate_grid(windows: pd.DataFrame, recordings: pd.DataFrame) -> pd.DataFrame:
    thresholds = sorted(
        set(np.round(np.arange(0.02, 0.52, 0.02), 3)).union(
            np.round(np.arange(0.55, 0.96, 0.05), 3)
        ).union({0.03, 0.05, 0.075, 0.10, 0.15, 0.30, 0.50, 0.97, 0.98, 0.99})
    )
    rows = []
    for split in sorted(recordings["split"].unique()):
        split_recordings = recordings[recordings["split"].eq(split)]
        split_windows = windows[windows["split"].eq(split)]
        for score_column in ("keras_score", "int8_score"):
            for policy in ("single", "consecutive2", "two_of_three"):
                for threshold in thresholds:
                    rows.append(
                        {
                            "split": split,
                            **evaluate_policy(
                                split_windows,
                                split_recordings,
                                score_column,
                                threshold,
                                policy,
                            ),
                        }
                    )
    return pd.DataFrame(rows)


def evaluate_energy_gate_grid(windows: pd.DataFrame, recordings: pd.DataFrame) -> pd.DataFrame:
    thresholds = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95)
    rms_thresholds = (0.0, 0.0002, 0.0004, 0.0006, 0.0008, 0.0010, 0.0015, 0.0020, 0.0030)
    rows = []
    for split in sorted(recordings["split"].unique()):
        split_recordings = recordings[recordings["split"].eq(split)]
        split_windows = windows[windows["split"].eq(split)]
        for policy in ("consecutive2", "two_of_three"):
            for threshold in thresholds:
                for min_window_rms in rms_thresholds:
                    rows.append(
                        {
                            "split": split,
                            **evaluate_policy(
                                split_windows,
                                split_recordings,
                                "int8_score",
                                threshold,
                                policy,
                                min_window_rms=min_window_rms,
                            ),
                        }
                    )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    artifact_dir = args.artifact_dir.resolve()
    manifest_path = args.manifest.resolve()
    icsd_root = args.icsd_root.resolve()
    config = yaml.safe_load((artifact_dir / "resolved_config.yaml").read_text())
    suffix = "_limited" if args.limit_recordings else ""
    windows_path = artifact_dir / f"streaming_window_scores{suffix}.csv"
    recordings_path = artifact_dir / f"streaming_recordings{suffix}.csv"

    recordings = build_recordings(
        manifest_path,
        icsd_root,
        args.splits,
        limit_recordings=args.limit_recordings,
    )
    print(f"Streaming recordings: {len(recordings)}", flush=True)
    if args.force_rescore or not windows_path.exists() or not recordings_path.exists():
        windows, recording_frame = score_recordings(
            recordings,
            artifact_dir,
            config,
            inference_batch_size=args.inference_batch_size,
        )
        windows.to_csv(windows_path, index=False)
        recording_frame.to_csv(recordings_path, index=False)
    else:
        windows = pd.read_csv(windows_path)
        recording_frame = pd.read_csv(recordings_path)
        expected_ids = {recording.recording_id for recording in recordings}
        windows = windows[windows["recording_id"].isin(expected_ids)]
        recording_frame = recording_frame[recording_frame["recording_id"].isin(expected_ids)]
        current = {recording.recording_id: recording for recording in recordings}
        recording_frame["source_name"] = recording_frame["recording_id"].map(
            lambda value: current[value].source_name
        )
        recording_frame["positive_kind"] = recording_frame["recording_id"].map(
            lambda value: current[value].positive_kind
        )
        recording_frame["events_json"] = recording_frame["recording_id"].map(
            lambda value: json.dumps(current[value].events)
        )
        recording_frame.to_csv(recordings_path, index=False)
        print(f"Reusing {len(windows)} saved streaming window scores", flush=True)

    metrics = evaluate_grid(windows, recording_frame)
    metrics_path = artifact_dir / f"streaming_policy_grid{suffix}.csv"
    metrics.to_csv(metrics_path, index=False)
    energy_metrics = evaluate_energy_gate_grid(windows, recording_frame)
    energy_metrics_path = artifact_dir / f"streaming_energy_gate_grid{suffix}.csv"
    energy_metrics.to_csv(energy_metrics_path, index=False)
    display_columns = [
        "split",
        "score_backend",
        "policy",
        "threshold",
        "episode_recall",
        "target_mic_positive_recording_recall",
        "false_uploads_per_hour",
        "target_mic_false_uploads_per_hour",
        "median_episode_latency_s",
    ]
    validation = metrics[
        metrics["split"].eq("val")
        & metrics["score_backend"].eq("int8_score")
        & metrics["episode_recall"].ge(0.95)
        & metrics["target_mic_positive_recording_recall"].ge(0.95)
    ].sort_values(["false_uploads_per_hour", "target_mic_false_uploads_per_hour"])
    print("\nBest validation policies meeting both 95% recall constraints:")
    print(validation[display_columns].head(15).to_string(index=False))
    print(f"\nSaved scores: {windows_path}")
    print(f"Saved recordings: {recordings_path}")
    print(f"Saved policy grid: {metrics_path}")
    print(f"Saved energy-gate grid: {energy_metrics_path}")


if __name__ == "__main__":
    main()
