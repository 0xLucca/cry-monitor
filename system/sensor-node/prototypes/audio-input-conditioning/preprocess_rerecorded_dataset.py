#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy import signal


REPO_ROOT = Path(__file__).resolve().parents[4]
PROTOTYPE_DIR = Path(__file__).resolve().parent
DEFAULT_RECORDED_DIR = (
    REPO_ROOT
    / "system"
    / "sensor-node"
    / "prototypes"
    / "audio-dataset-rerecord"
    / "runs"
    / "my-run"
    / "cry"
)
DEFAULT_REFERENCE_DIR = REPO_ROOT / "ml" / "datasets" / "esp32_trigger_dataset_normalized" / "cry"
DEFAULT_OUTPUT_DIR = PROTOTYPE_DIR / "generated" / "my-run-conditioned" / "cry"
DEFAULT_SUMMARY_JSON = PROTOTYPE_DIR / "generated" / "my-run-conditioned" / "summary.json"
DEFAULT_SUMMARY_CSV = PROTOTYPE_DIR / "generated" / "my-run-conditioned" / "summary.csv"
DEFAULT_FRONTEND_CONFIG = (
    REPO_ROOT / "ml" / "esp32_trigger_model" / "artifacts/trigger_v1" / "resolved_config.yaml"
)
ML_ROOT = REPO_ROOT / "ml" / "esp32_trigger_model"

if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

try:
    from esp32_trigger.frontend import (
        center_crop_or_pad_pcm16,
        compute_frontend_features,
        load_frontend_config,
    )
except Exception:  # noqa: BLE001
    center_crop_or_pad_pcm16 = None
    compute_frontend_features = None
    load_frontend_config = None


@dataclass
class FileSummary:
    recorded_path: str
    output_path: str
    reference_path: str
    sample_rate_hz: int
    sample_count: int
    input_rms: float
    reference_rms: float | None
    output_rms: float
    input_peak: float
    output_peak: float
    applied_gain_db: float
    frontend_distance_before: float | None
    frontend_distance_after: float | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Condition rerecorded microphone WAVs so they look closer to the normalized dataset."
    )
    parser.add_argument(
        "--recorded-dir",
        default=str(DEFAULT_RECORDED_DIR),
        help="Directory with rerecorded microphone WAV files.",
    )
    parser.add_argument(
        "--reference-dir",
        default=str(DEFAULT_REFERENCE_DIR),
        help="Directory with normalized reference WAV files matched by filename.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory where conditioned WAV files will be written.",
    )
    parser.add_argument(
        "--summary-json",
        default=str(DEFAULT_SUMMARY_JSON),
        help="Output JSON summary path.",
    )
    parser.add_argument(
        "--summary-csv",
        default=str(DEFAULT_SUMMARY_CSV),
        help="Output CSV summary path.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Target sample rate for loading and writing audio.",
    )
    parser.add_argument(
        "--highpass-hz",
        type=float,
        default=0.0,
        help="High-pass cutoff in Hz.",
    )
    parser.add_argument(
        "--highpass-order",
        type=int,
        default=2,
        help="High-pass Butterworth order.",
    )
    parser.add_argument(
        "--lowpass-hz",
        type=float,
        default=3200.0,
        help="Low-pass cutoff in Hz.",
    )
    parser.add_argument(
        "--lowpass-order",
        type=int,
        default=4,
        help="Low-pass Butterworth order.",
    )
    parser.add_argument(
        "--target-rms",
        type=float,
        default=0.16,
        help="Target RMS after filtering. This fixed default matches the current general tuned preset.",
    )
    parser.add_argument(
        "--reference-target-rms",
        action="store_true",
        help="Use the median RMS from the matched reference set instead of the fixed --target-rms value.",
    )
    parser.add_argument(
        "--target-peak",
        type=float,
        default=0.98,
        help="Peak ceiling applied after gain normalization.",
    )
    parser.add_argument(
        "--max-gain-db",
        type=float,
        default=32.0,
        help="Maximum gain that can be applied during normalization.",
    )
    parser.add_argument(
        "--frontend-config",
        default=str(DEFAULT_FRONTEND_CONFIG),
        help="Model frontend config used for before/after comparison.",
    )
    parser.add_argument(
        "--no-frontend-metrics",
        action="store_true",
        help="Skip model frontend comparisons.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing conditioned WAV files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit for quick experiments.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print every processed file.",
    )
    return parser.parse_args()


def compute_rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def compute_peak(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.max(np.abs(audio)))


def load_audio(path: Path, sample_rate_hz: int) -> np.ndarray:
    audio, _ = librosa.load(path, sr=sample_rate_hz, mono=True)
    return np.asarray(audio, dtype=np.float32)


def write_audio(path: Path, audio: np.ndarray, sample_rate_hz: int) -> None:
    clipped = np.clip(audio, -1.0, 0.9999695).astype(np.float32, copy=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, clipped, sample_rate_hz, subtype="PCM_16")


def match_reference_path(recorded_path: Path, reference_dir: Path) -> Path:
    reference_name = recorded_path.name.replace("_rerecorded", "")
    return reference_dir / reference_name


def build_sos(
    sample_rate_hz: int,
    highpass_hz: float,
    highpass_order: int,
    lowpass_hz: float,
    lowpass_order: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    nyquist_hz = sample_rate_hz / 2.0
    highpass_sos = None
    lowpass_sos = None

    if 0.0 < highpass_hz < nyquist_hz:
        highpass_sos = signal.butter(
            highpass_order,
            highpass_hz,
            btype="highpass",
            fs=sample_rate_hz,
            output="sos",
        )
    if 0.0 < lowpass_hz < nyquist_hz:
        lowpass_sos = signal.butter(
            lowpass_order,
            lowpass_hz,
            btype="lowpass",
            fs=sample_rate_hz,
            output="sos",
        )

    return highpass_sos, lowpass_sos


def condition_audio(
    audio: np.ndarray,
    highpass_sos: np.ndarray | None,
    lowpass_sos: np.ndarray | None,
    target_rms: float,
    max_gain_db: float,
    target_peak: float,
) -> tuple[np.ndarray, float]:
    conditioned = np.asarray(audio, dtype=np.float64)
    conditioned = conditioned - float(np.mean(conditioned))

    if highpass_sos is not None:
        conditioned = signal.sosfiltfilt(highpass_sos, conditioned)
    if lowpass_sos is not None:
        conditioned = signal.sosfiltfilt(lowpass_sos, conditioned)

    current_rms = compute_rms(conditioned)
    max_gain_linear = 10.0 ** (max_gain_db / 20.0)
    if current_rms > 0.0 and target_rms > 0.0:
        gain_linear = min(target_rms / current_rms, max_gain_linear)
    else:
        gain_linear = 1.0
    conditioned = conditioned * gain_linear

    peak = compute_peak(conditioned)
    if peak > target_peak > 0.0:
        conditioned = conditioned * (target_peak / peak)

    conditioned = np.clip(conditioned, -1.0, 0.9999695)
    gain_db = 20.0 * np.log10(max(gain_linear, 1e-12))
    return conditioned.astype(np.float32), float(gain_db)


def to_pcm16(audio: np.ndarray) -> np.ndarray:
    clipped = np.clip(audio, -1.0, 0.9999695)
    return np.round(clipped * 32768.0).astype(np.int16)


def compute_frontend_distance(
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    frontend_config,
) -> float:
    pcm_a = center_crop_or_pad_pcm16(to_pcm16(audio_a), frontend_config.input_samples)
    pcm_b = center_crop_or_pad_pcm16(to_pcm16(audio_b), frontend_config.input_samples)
    features_a = compute_frontend_features(pcm_a, frontend_config)["normalized_log_mel"]
    features_b = compute_frontend_features(pcm_b, frontend_config)["normalized_log_mel"]
    return float(np.mean(np.abs(features_a - features_b)))


def estimate_target_rms(
    recorded_paths: list[Path],
    reference_dir: Path,
    sample_rate_hz: int,
) -> tuple[float, int]:
    rms_values: list[float] = []

    for recorded_path in recorded_paths:
        reference_path = match_reference_path(recorded_path, reference_dir)
        if not reference_path.exists():
            continue
        reference_audio = load_audio(reference_path, sample_rate_hz)
        rms_values.append(compute_rms(reference_audio))

    if rms_values:
        return float(np.median(rms_values)), len(rms_values)

    return 0.13, 0


def write_csv(summary_csv: Path, file_summaries: list[FileSummary]) -> None:
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(file_summaries[0]).keys()))
        writer.writeheader()
        for row in file_summaries:
            writer.writerow(asdict(row))


def write_json(summary_json: Path, payload: dict) -> None:
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    recorded_dir = Path(args.recorded_dir)
    reference_dir = Path(args.reference_dir)
    output_dir = Path(args.output_dir)
    summary_json = Path(args.summary_json)
    summary_csv = Path(args.summary_csv)

    if not recorded_dir.is_dir():
        raise FileNotFoundError(f"Missing recorded directory: {recorded_dir}")

    recorded_paths = sorted(recorded_dir.glob("*.wav"))
    if args.limit is not None:
        recorded_paths = recorded_paths[: args.limit]
    if not recorded_paths:
        raise FileNotFoundError(f"No WAV files found in {recorded_dir}")

    frontend_enabled = (
        not args.no_frontend_metrics
        and load_frontend_config is not None
        and compute_frontend_features is not None
        and center_crop_or_pad_pcm16 is not None
        and Path(args.frontend_config).exists()
    )
    frontend_config = load_frontend_config(args.frontend_config) if frontend_enabled else None

    target_rms = args.target_rms
    target_rms_source = "fixed_default" if args.target_rms == 0.16 else "cli"
    paired_reference_count = 0
    if args.reference_target_rms:
        target_rms, paired_reference_count = estimate_target_rms(
            recorded_paths,
            reference_dir,
            args.sample_rate,
        )
        target_rms_source = "reference_median" if paired_reference_count else "fallback"

    highpass_sos, lowpass_sos = build_sos(
        sample_rate_hz=args.sample_rate,
        highpass_hz=args.highpass_hz,
        highpass_order=args.highpass_order,
        lowpass_hz=args.lowpass_hz,
        lowpass_order=args.lowpass_order,
    )

    file_summaries: list[FileSummary] = []
    skipped_existing = 0

    for recorded_path in recorded_paths:
        output_path = output_dir / recorded_path.name
        if output_path.exists() and not args.overwrite:
            skipped_existing += 1
            if args.verbose:
                print(f"skip existing {output_path}")
            continue

        recorded_audio = load_audio(recorded_path, args.sample_rate)
        conditioned_audio, gain_db = condition_audio(
            recorded_audio,
            highpass_sos=highpass_sos,
            lowpass_sos=lowpass_sos,
            target_rms=target_rms,
            max_gain_db=args.max_gain_db,
            target_peak=args.target_peak,
        )
        write_audio(output_path, conditioned_audio, args.sample_rate)

        reference_path = match_reference_path(recorded_path, reference_dir)
        reference_audio = None
        reference_rms = None
        frontend_before = None
        frontend_after = None

        if reference_path.exists():
            reference_audio = load_audio(reference_path, args.sample_rate)
            reference_rms = compute_rms(reference_audio)
            if frontend_enabled:
                frontend_before = compute_frontend_distance(recorded_audio, reference_audio, frontend_config)
                frontend_after = compute_frontend_distance(conditioned_audio, reference_audio, frontend_config)

        file_summary = FileSummary(
            recorded_path=str(recorded_path.resolve()),
            output_path=str(output_path.resolve()),
            reference_path=str(reference_path.resolve()) if reference_path.exists() else "",
            sample_rate_hz=args.sample_rate,
            sample_count=int(conditioned_audio.shape[0]),
            input_rms=compute_rms(recorded_audio),
            reference_rms=reference_rms,
            output_rms=compute_rms(conditioned_audio),
            input_peak=compute_peak(recorded_audio),
            output_peak=compute_peak(conditioned_audio),
            applied_gain_db=gain_db,
            frontend_distance_before=frontend_before,
            frontend_distance_after=frontend_after,
        )
        file_summaries.append(file_summary)

        if args.verbose:
            print(
                f"wrote {output_path.name} "
                f"gain_db={gain_db:.2f} "
                f"rms={file_summary.input_rms:.5f}->{file_summary.output_rms:.5f}"
            )

    if not file_summaries:
        raise RuntimeError("No files were processed. Use --overwrite to rebuild existing outputs.")

    write_csv(summary_csv, file_summaries)

    frontend_before_values = [
        row.frontend_distance_before for row in file_summaries if row.frontend_distance_before is not None
    ]
    frontend_after_values = [
        row.frontend_distance_after for row in file_summaries if row.frontend_distance_after is not None
    ]

    summary_payload = {
        "recorded_dir": str(recorded_dir.resolve()),
        "reference_dir": str(reference_dir.resolve()) if reference_dir.exists() else str(reference_dir),
        "output_dir": str(output_dir.resolve()),
        "sample_rate_hz": args.sample_rate,
        "processed_files": len(file_summaries),
        "skipped_existing": skipped_existing,
        "target_rms": target_rms,
        "target_rms_source": target_rms_source,
        "paired_reference_count_for_target_rms": paired_reference_count,
        "highpass_hz": args.highpass_hz,
        "highpass_order": args.highpass_order,
        "lowpass_hz": args.lowpass_hz,
        "lowpass_order": args.lowpass_order,
        "max_gain_db": args.max_gain_db,
        "target_peak": args.target_peak,
        "frontend_metrics_enabled": frontend_enabled,
        "mean_input_rms": float(np.mean([row.input_rms for row in file_summaries])),
        "mean_output_rms": float(np.mean([row.output_rms for row in file_summaries])),
        "mean_reference_rms": float(
            np.mean([row.reference_rms for row in file_summaries if row.reference_rms is not None])
        )
        if any(row.reference_rms is not None for row in file_summaries)
        else None,
        "mean_frontend_distance_before": float(np.mean(frontend_before_values)) if frontend_before_values else None,
        "mean_frontend_distance_after": float(np.mean(frontend_after_values)) if frontend_after_values else None,
        "files": [asdict(row) for row in file_summaries],
    }
    write_json(summary_json, summary_payload)

    print(f"Processed {len(file_summaries)} WAV files")
    print(f"Wrote {summary_csv}")
    print(f"Wrote {summary_json}")
    if frontend_before_values and frontend_after_values:
        print(
            "Frontend distance mean "
            f"{np.mean(frontend_before_values):.4f} -> {np.mean(frontend_after_values):.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
