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
import tensorflow as tf


REPO_ROOT = Path(__file__).resolve().parents[4]
PROTOTYPE_DIR = Path(__file__).resolve().parent
ML_ROOT = REPO_ROOT / "ml" / "esp32_trigger_model"
DEFAULT_MODEL_DIR = ML_ROOT / "artifacts/trigger_v1"
DEFAULT_CONFIG_PATH = DEFAULT_MODEL_DIR / "resolved_config.yaml"
DEFAULT_THRESHOLD_PATH = DEFAULT_MODEL_DIR / "threshold_selection.json"
DEFAULT_RAW_DIR = (
    REPO_ROOT
    / "system"
    / "sensor-node"
    / "prototypes"
    / "audio-dataset-rerecord"
    / "runs"
    / "my-run"
    / "cry"
)
DEFAULT_CONDITIONED_DIR = PROTOTYPE_DIR / "generated" / "my-run-conditioned" / "cry"
DEFAULT_REFERENCE_DIR = REPO_ROOT / "ml" / "datasets" / "esp32_trigger_dataset_normalized" / "cry"
DEFAULT_OUTPUT_DIR = PROTOTYPE_DIR / "generated" / "inference-comparison"
DEFAULT_SUMMARY_JSON = DEFAULT_OUTPUT_DIR / "summary.json"
DEFAULT_SUMMARY_CSV = DEFAULT_OUTPUT_DIR / "per_file.csv"

if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from esp32_trigger.frontend import center_crop_or_pad_pcm16, compute_frontend_features, load_frontend_config


@dataclass
class FileComparison:
    sample_name: str
    raw_path: str
    conditioned_path: str
    reference_path: str
    raw_score: float
    raw_label: str
    conditioned_score: float
    conditioned_label: str
    reference_score: float
    reference_label: str
    raw_abs_delta_to_reference: float
    conditioned_abs_delta_to_reference: float
    improvement_vs_raw: float


class HostModelRunner:
    def __init__(self, model_path: Path, threshold: float) -> None:
        self.threshold = threshold
        self.interpreter = tf.lite.Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()[0]
        self.output_details = self.interpreter.get_output_details()[0]
        self.input_scale, self.input_zero_point = self.input_details["quantization"]
        self.output_scale, self.output_zero_point = self.output_details["quantization"]

    def quantize_input(self, normalized_log_mel: np.ndarray) -> np.ndarray:
        frame_count, mel_bins = normalized_log_mel.shape
        tensor = np.asarray(normalized_log_mel, dtype=np.float32).reshape(1, frame_count, mel_bins, 1)
        quantized = np.round(tensor / self.input_scale + self.input_zero_point)
        return np.clip(quantized, -128, 127).astype(np.int8)

    def run(self, normalized_log_mel: np.ndarray) -> tuple[float, str]:
        quantized_input = self.quantize_input(normalized_log_mel)
        self.interpreter.set_tensor(self.input_details["index"], quantized_input)
        self.interpreter.invoke()
        output_quantized = int(self.interpreter.get_tensor(self.output_details["index"]).reshape(-1)[0])
        output_score = float((output_quantized - self.output_zero_point) * self.output_scale)
        output_label = "cry" if output_score >= self.threshold else "non_cry"
        return output_score, output_label


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare TFLite inference scores for raw, conditioned, and reference cry WAVs."
    )
    parser.add_argument(
        "--raw-dir",
        default=str(DEFAULT_RAW_DIR),
        help="Directory with raw rerecorded WAVs.",
    )
    parser.add_argument(
        "--conditioned-dir",
        default=str(DEFAULT_CONDITIONED_DIR),
        help="Directory with conditioned rerecorded WAVs.",
    )
    parser.add_argument(
        "--reference-dir",
        default=str(DEFAULT_REFERENCE_DIR),
        help="Directory with normalized reference WAVs.",
    )
    parser.add_argument(
        "--model-dir",
        default=str(DEFAULT_MODEL_DIR),
        help="Directory containing cry_trigger_int8.tflite and threshold_selection.json.",
    )
    parser.add_argument(
        "--config-path",
        default=str(DEFAULT_CONFIG_PATH),
        help="Frontend config path.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for comparison outputs.",
    )
    parser.add_argument(
        "--summary-json",
        default=str(DEFAULT_SUMMARY_JSON),
        help="Summary JSON output path.",
    )
    parser.add_argument(
        "--summary-csv",
        default=str(DEFAULT_SUMMARY_CSV),
        help="Per-file CSV output path.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Audio sample rate.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit for quick runs.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-file results.",
    )
    return parser.parse_args()


def load_threshold(path: Path) -> float:
    data = json.loads(path.read_text(encoding="utf-8"))
    return float(data["recommended_trigger_threshold"]["threshold"])


def load_wav_as_pcm16(path: Path, sample_rate_hz: int) -> np.ndarray:
    audio, _ = librosa.load(path, sr=sample_rate_hz, mono=True)
    clipped = np.clip(audio, -1.0, 0.9999695)
    return np.round(clipped * 32768.0).astype(np.int16)


def score_wav(
    path: Path,
    sample_rate_hz: int,
    frontend_config,
    runner: HostModelRunner,
) -> tuple[float, str]:
    pcm16 = load_wav_as_pcm16(path, sample_rate_hz)
    cropped = center_crop_or_pad_pcm16(pcm16, frontend_config.input_samples)
    features = compute_frontend_features(cropped, frontend_config)["normalized_log_mel"]
    return runner.run(features)


def reference_name_from_conditioned(path: Path) -> str:
    return path.name.replace("_rerecorded", "")


def write_csv(path: Path, rows: list[FileComparison]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def main() -> int:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    conditioned_dir = Path(args.conditioned_dir)
    reference_dir = Path(args.reference_dir)
    model_dir = Path(args.model_dir)
    summary_json = Path(args.summary_json)
    summary_csv = Path(args.summary_csv)

    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Missing raw directory: {raw_dir}")
    if not conditioned_dir.is_dir():
        raise FileNotFoundError(f"Missing conditioned directory: {conditioned_dir}")
    if not reference_dir.is_dir():
        raise FileNotFoundError(f"Missing reference directory: {reference_dir}")

    threshold = load_threshold(model_dir / "threshold_selection.json")
    frontend_config = load_frontend_config(args.config_path)
    runner = HostModelRunner(model_dir / "cry_trigger_int8.tflite", threshold)

    conditioned_paths = sorted(conditioned_dir.glob("*.wav"))
    if args.limit is not None:
        conditioned_paths = conditioned_paths[: args.limit]
    if not conditioned_paths:
        raise FileNotFoundError(f"No WAV files found in {conditioned_dir}")

    comparisons: list[FileComparison] = []
    for conditioned_path in conditioned_paths:
        raw_path = raw_dir / conditioned_path.name
        reference_path = reference_dir / reference_name_from_conditioned(conditioned_path)
        if not raw_path.exists():
            raise FileNotFoundError(f"Missing raw counterpart for {conditioned_path.name}: {raw_path}")
        if not reference_path.exists():
            raise FileNotFoundError(
                f"Missing reference counterpart for {conditioned_path.name}: {reference_path}"
            )

        raw_score, raw_label = score_wav(raw_path, args.sample_rate, frontend_config, runner)
        conditioned_score, conditioned_label = score_wav(
            conditioned_path,
            args.sample_rate,
            frontend_config,
            runner,
        )
        reference_score, reference_label = score_wav(
            reference_path,
            args.sample_rate,
            frontend_config,
            runner,
        )

        raw_delta = abs(raw_score - reference_score)
        conditioned_delta = abs(conditioned_score - reference_score)
        row = FileComparison(
            sample_name=conditioned_path.name,
            raw_path=str(raw_path.resolve()),
            conditioned_path=str(conditioned_path.resolve()),
            reference_path=str(reference_path.resolve()),
            raw_score=raw_score,
            raw_label=raw_label,
            conditioned_score=conditioned_score,
            conditioned_label=conditioned_label,
            reference_score=reference_score,
            reference_label=reference_label,
            raw_abs_delta_to_reference=raw_delta,
            conditioned_abs_delta_to_reference=conditioned_delta,
            improvement_vs_raw=raw_delta - conditioned_delta,
        )
        comparisons.append(row)

        if args.verbose:
            print(
                f"{conditioned_path.name} "
                f"ref={reference_score:.4f} raw={raw_score:.4f} cond={conditioned_score:.4f} "
                f"improvement={row.improvement_vs_raw:.4f}"
            )

    write_csv(summary_csv, comparisons)

    raw_scores = np.asarray([row.raw_score for row in comparisons], dtype=np.float64)
    conditioned_scores = np.asarray([row.conditioned_score for row in comparisons], dtype=np.float64)
    reference_scores = np.asarray([row.reference_score for row in comparisons], dtype=np.float64)
    raw_deltas = np.asarray([row.raw_abs_delta_to_reference for row in comparisons], dtype=np.float64)
    conditioned_deltas = np.asarray(
        [row.conditioned_abs_delta_to_reference for row in comparisons],
        dtype=np.float64,
    )
    improvements = np.asarray([row.improvement_vs_raw for row in comparisons], dtype=np.float64)

    summary = {
        "raw_dir": str(raw_dir.resolve()),
        "conditioned_dir": str(conditioned_dir.resolve()),
        "reference_dir": str(reference_dir.resolve()),
        "model_path": str((model_dir / "cry_trigger_int8.tflite").resolve()),
        "threshold": threshold,
        "processed_files": len(comparisons),
        "reference_predicted_cry_count": int(sum(row.reference_label == "cry" for row in comparisons)),
        "raw_predicted_cry_count": int(sum(row.raw_label == "cry" for row in comparisons)),
        "conditioned_predicted_cry_count": int(sum(row.conditioned_label == "cry" for row in comparisons)),
        "mean_reference_score": float(np.mean(reference_scores)),
        "mean_raw_score": float(np.mean(raw_scores)),
        "mean_conditioned_score": float(np.mean(conditioned_scores)),
        "mean_raw_abs_delta_to_reference": float(np.mean(raw_deltas)),
        "mean_conditioned_abs_delta_to_reference": float(np.mean(conditioned_deltas)),
        "mean_improvement_vs_raw": float(np.mean(improvements)),
        "median_improvement_vs_raw": float(np.median(improvements)),
        "improved_file_count": int(sum(value > 0.0 for value in improvements)),
        "worsened_file_count": int(sum(value < 0.0 for value in improvements)),
        "files": [asdict(row) for row in comparisons],
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Processed {len(comparisons)} file triplets")
    print(f"Wrote {summary_csv}")
    print(f"Wrote {summary_json}")
    print(
        "Mean abs score delta to reference "
        f"{float(np.mean(raw_deltas)):.4f} -> {float(np.mean(conditioned_deltas)):.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
