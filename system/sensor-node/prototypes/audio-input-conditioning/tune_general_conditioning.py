#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf


REPO_ROOT = Path(__file__).resolve().parents[4]
PROTOTYPE_DIR = Path(__file__).resolve().parent
ML_ROOT = REPO_ROOT / "ml" / "esp32_trigger_model"
CRY_RECORDED_DIR = (
    REPO_ROOT
    / "system"
    / "sensor-node"
    / "prototypes"
    / "audio-dataset-rerecord"
    / "runs"
    / "my-run"
    / "cry"
)
CRY_REFERENCE_DIR = REPO_ROOT / "ml" / "datasets" / "esp32_trigger_dataset_normalized" / "cry"
NON_CRY_RECORDED_DIR = REPO_ROOT / "ml" / "datasets" / "esp32_trigger_dataset_rerecorded_mic" / "non_cry"
NON_CRY_REFERENCE_DIR = REPO_ROOT / "ml" / "datasets" / "esp32_trigger_dataset_normalized" / "non_cry"
DEFAULT_MODEL_DIR = ML_ROOT / "artifacts/trigger_v1"
DEFAULT_CONFIG_PATH = DEFAULT_MODEL_DIR / "resolved_config.yaml"
DEFAULT_OUTPUT_DIR = PROTOTYPE_DIR / "generated" / "general-tuning"
DEFAULT_SUMMARY_JSON = DEFAULT_OUTPUT_DIR / "summary.json"
DEFAULT_CANDIDATES_CSV = DEFAULT_OUTPUT_DIR / "candidates.csv"

if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))
if str(PROTOTYPE_DIR) not in sys.path:
    sys.path.insert(0, str(PROTOTYPE_DIR))

from esp32_trigger.frontend import center_crop_or_pad_pcm16, compute_frontend_features, load_frontend_config
from preprocess_rerecorded_dataset import build_sos, compute_rms, condition_audio, load_audio, match_reference_path


@dataclass
class Example:
    split: str
    recorded_path: str
    reference_path: str
    recorded_audio: np.ndarray
    reference_audio: np.ndarray
    raw_score: float
    reference_score: float


@dataclass
class CandidateResult:
    highpass_hz: float
    lowpass_hz: float
    target_rms: float
    max_gain_db: float
    cry_recall: float
    non_cry_specificity: float
    balanced_accuracy: float
    precision: float
    overall_accuracy: float
    cry_mean_score: float
    non_cry_mean_score: float
    score_gap: float
    mean_abs_delta_to_reference: float
    cry_mean_abs_delta_to_reference: float
    non_cry_mean_abs_delta_to_reference: float
    mean_improvement_vs_raw: float
    cry_mean_improvement_vs_raw: float
    non_cry_mean_improvement_vs_raw: float
    predicted_cry_count: int


class HostModelRunner:
    def __init__(self, model_path: Path, threshold: float) -> None:
        self.threshold = threshold
        self.interpreter = tf.lite.Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()[0]
        self.output_details = self.interpreter.get_output_details()[0]
        self.input_scale, self.input_zero_point = self.input_details["quantization"]
        self.output_scale, self.output_zero_point = self.output_details["quantization"]

    def run(self, normalized_log_mel: np.ndarray) -> float:
        frame_count, mel_bins = normalized_log_mel.shape
        tensor = np.asarray(normalized_log_mel, dtype=np.float32).reshape(1, frame_count, mel_bins, 1)
        quantized = np.round(tensor / self.input_scale + self.input_zero_point)
        quantized = np.clip(quantized, -128, 127).astype(np.int8)
        self.interpreter.set_tensor(self.input_details["index"], quantized)
        self.interpreter.invoke()
        output_quantized = int(self.interpreter.get_tensor(self.output_details["index"]).reshape(-1)[0])
        return float((output_quantized - self.output_zero_point) * self.output_scale)


def parse_csv_floats(value: str) -> list[float]:
    items = [item.strip() for item in value.split(",")]
    return [float(item) for item in items if item]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tune one class-agnostic conditioning chain against rerecorded cry and non_cry sets."
    )
    parser.add_argument("--cry-recorded-dir", default=str(CRY_RECORDED_DIR))
    parser.add_argument("--cry-reference-dir", default=str(CRY_REFERENCE_DIR))
    parser.add_argument("--non-cry-recorded-dir", default=str(NON_CRY_RECORDED_DIR))
    parser.add_argument("--non-cry-reference-dir", default=str(NON_CRY_REFERENCE_DIR))
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--config-path", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--summary-json", default=str(DEFAULT_SUMMARY_JSON))
    parser.add_argument("--candidates-csv", default=str(DEFAULT_CANDIDATES_CSV))
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--highpass-values", default="0,60,80,120,150")
    parser.add_argument("--lowpass-values", default="0,6000,5000,4500,4000,3500,3200")
    parser.add_argument("--target-rms-values", default="0.10,0.12,0.14,0.16,0.18")
    parser.add_argument("--max-gain-db-values", default="24,28,32")
    parser.add_argument("--limit-per-split", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def load_threshold(path: Path) -> float:
    data = json.loads(path.read_text(encoding="utf-8"))
    return float(data["recommended_trigger_threshold"]["threshold"])


def to_pcm16(audio: np.ndarray) -> np.ndarray:
    clipped = np.clip(audio, -1.0, 0.9999695)
    return np.round(clipped * 32768.0).astype(np.int16)


def score_audio(
    audio: np.ndarray,
    frontend_config,
    runner: HostModelRunner,
) -> float:
    pcm16 = center_crop_or_pad_pcm16(to_pcm16(audio), frontend_config.input_samples)
    features = compute_frontend_features(pcm16, frontend_config)["normalized_log_mel"]
    return runner.run(features)


def collect_examples(
    split: str,
    recorded_dir: Path,
    reference_dir: Path,
    sample_rate_hz: int,
    frontend_config,
    runner: HostModelRunner,
    limit: int | None,
) -> list[Example]:
    recorded_paths = sorted(recorded_dir.glob("*.wav"))
    if limit is not None:
        recorded_paths = recorded_paths[:limit]

    examples: list[Example] = []
    for recorded_path in recorded_paths:
        reference_path = match_reference_path(recorded_path, reference_dir)
        if not reference_path.exists():
            continue
        recorded_audio = load_audio(recorded_path, sample_rate_hz)
        reference_audio = load_audio(reference_path, sample_rate_hz)
        examples.append(
            Example(
                split=split,
                recorded_path=str(recorded_path.resolve()),
                reference_path=str(reference_path.resolve()),
                recorded_audio=recorded_audio,
                reference_audio=reference_audio,
                raw_score=score_audio(recorded_audio, frontend_config, runner),
                reference_score=score_audio(reference_audio, frontend_config, runner),
            )
        )
    return examples


def evaluate_candidate(
    examples: list[Example],
    frontend_config,
    runner: HostModelRunner,
    threshold: float,
    highpass_hz: float,
    lowpass_hz: float,
    target_rms: float,
    max_gain_db: float,
) -> CandidateResult:
    highpass_sos, lowpass_sos = build_sos(
        sample_rate_hz=frontend_config.sample_rate_hz,
        highpass_hz=highpass_hz,
        highpass_order=2,
        lowpass_hz=lowpass_hz,
        lowpass_order=4,
    )

    scores_by_split: dict[str, list[float]] = {"cry": [], "non_cry": []}
    raw_improvements_by_split: dict[str, list[float]] = {"cry": [], "non_cry": []}
    deltas_by_split: dict[str, list[float]] = {"cry": [], "non_cry": []}
    predicted_cry_count = 0
    true_positive = 0
    false_positive = 0
    true_negative = 0
    false_negative = 0

    for example in examples:
        conditioned_audio, _gain_db = condition_audio(
            example.recorded_audio,
            highpass_sos=highpass_sos,
            lowpass_sos=lowpass_sos,
            target_rms=target_rms,
            max_gain_db=max_gain_db,
            target_peak=0.98,
        )
        conditioned_score = score_audio(conditioned_audio, frontend_config, runner)
        conditioned_delta = abs(conditioned_score - example.reference_score)
        raw_delta = abs(example.raw_score - example.reference_score)

        scores_by_split[example.split].append(conditioned_score)
        deltas_by_split[example.split].append(conditioned_delta)
        raw_improvements_by_split[example.split].append(raw_delta - conditioned_delta)

        predicted_cry = conditioned_score >= threshold
        if predicted_cry:
            predicted_cry_count += 1

        if example.split == "cry":
            if predicted_cry:
                true_positive += 1
            else:
                false_negative += 1
        else:
            if predicted_cry:
                false_positive += 1
            else:
                true_negative += 1

    cry_recall = true_positive / max(true_positive + false_negative, 1)
    non_cry_specificity = true_negative / max(true_negative + false_positive, 1)
    balanced_accuracy = 0.5 * (cry_recall + non_cry_specificity)
    precision = true_positive / max(true_positive + false_positive, 1)
    overall_accuracy = (true_positive + true_negative) / max(len(examples), 1)

    combined_deltas = deltas_by_split["cry"] + deltas_by_split["non_cry"]
    combined_improvements = raw_improvements_by_split["cry"] + raw_improvements_by_split["non_cry"]

    return CandidateResult(
        highpass_hz=highpass_hz,
        lowpass_hz=lowpass_hz,
        target_rms=target_rms,
        max_gain_db=max_gain_db,
        cry_recall=cry_recall,
        non_cry_specificity=non_cry_specificity,
        balanced_accuracy=balanced_accuracy,
        precision=precision,
        overall_accuracy=overall_accuracy,
        cry_mean_score=float(np.mean(scores_by_split["cry"])),
        non_cry_mean_score=float(np.mean(scores_by_split["non_cry"])),
        score_gap=float(np.mean(scores_by_split["cry"]) - np.mean(scores_by_split["non_cry"])),
        mean_abs_delta_to_reference=float(np.mean(combined_deltas)),
        cry_mean_abs_delta_to_reference=float(np.mean(deltas_by_split["cry"])),
        non_cry_mean_abs_delta_to_reference=float(np.mean(deltas_by_split["non_cry"])),
        mean_improvement_vs_raw=float(np.mean(combined_improvements)),
        cry_mean_improvement_vs_raw=float(np.mean(raw_improvements_by_split["cry"])),
        non_cry_mean_improvement_vs_raw=float(np.mean(raw_improvements_by_split["non_cry"])),
        predicted_cry_count=predicted_cry_count,
    )


def write_candidates_csv(path: Path, rows: list[CandidateResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def main() -> int:
    args = parse_args()
    model_dir = Path(args.model_dir)
    frontend_config = load_frontend_config(args.config_path)
    threshold = load_threshold(model_dir / "threshold_selection.json")
    runner = HostModelRunner(model_dir / "cry_trigger_int8.tflite", threshold)

    cry_examples = collect_examples(
        split="cry",
        recorded_dir=Path(args.cry_recorded_dir),
        reference_dir=Path(args.cry_reference_dir),
        sample_rate_hz=args.sample_rate,
        frontend_config=frontend_config,
        runner=runner,
        limit=args.limit_per_split,
    )
    non_cry_examples = collect_examples(
        split="non_cry",
        recorded_dir=Path(args.non_cry_recorded_dir),
        reference_dir=Path(args.non_cry_reference_dir),
        sample_rate_hz=args.sample_rate,
        frontend_config=frontend_config,
        runner=runner,
        limit=args.limit_per_split,
    )
    examples = cry_examples + non_cry_examples
    if not examples:
        raise RuntimeError("No paired examples were loaded for tuning.")

    raw_cry_recall = sum(example.raw_score >= threshold for example in cry_examples) / max(len(cry_examples), 1)
    raw_non_cry_specificity = sum(example.raw_score < threshold for example in non_cry_examples) / max(
        len(non_cry_examples),
        1,
    )
    raw_balanced_accuracy = 0.5 * (raw_cry_recall + raw_non_cry_specificity)
    raw_mean_abs_delta = float(
        np.mean([abs(example.raw_score - example.reference_score) for example in examples])
    )

    highpass_values = parse_csv_floats(args.highpass_values)
    lowpass_values = parse_csv_floats(args.lowpass_values)
    target_rms_values = parse_csv_floats(args.target_rms_values)
    max_gain_db_values = parse_csv_floats(args.max_gain_db_values)

    candidates: list[CandidateResult] = []
    total_candidates = (
        len(highpass_values) * len(lowpass_values) * len(target_rms_values) * len(max_gain_db_values)
    )
    candidate_index = 0

    for highpass_hz in highpass_values:
        for lowpass_hz in lowpass_values:
            for target_rms in target_rms_values:
                for max_gain_db in max_gain_db_values:
                    candidate_index += 1
                    result = evaluate_candidate(
                        examples=examples,
                        frontend_config=frontend_config,
                        runner=runner,
                        threshold=threshold,
                        highpass_hz=highpass_hz,
                        lowpass_hz=lowpass_hz,
                        target_rms=target_rms,
                        max_gain_db=max_gain_db,
                    )
                    candidates.append(result)
                    if args.verbose:
                        print(
                            f"[{candidate_index}/{total_candidates}] "
                            f"hp={highpass_hz:.0f} lp={lowpass_hz:.0f} "
                            f"rms={target_rms:.2f} gain={max_gain_db:.0f} "
                            f"ba={result.balanced_accuracy:.4f} "
                            f"delta={result.mean_abs_delta_to_reference:.4f}"
                        )

    candidates.sort(
        key=lambda row: (
            -row.balanced_accuracy,
            -row.precision,
            row.mean_abs_delta_to_reference,
            -row.mean_improvement_vs_raw,
        )
    )
    best = candidates[0]

    candidates_csv = Path(args.candidates_csv)
    summary_json = Path(args.summary_json)
    write_candidates_csv(candidates_csv, candidates)

    summary = {
        "model_path": str((model_dir / "cry_trigger_int8.tflite").resolve()),
        "threshold": threshold,
        "cry_example_count": len(cry_examples),
        "non_cry_example_count": len(non_cry_examples),
        "raw_baseline": {
            "cry_recall": raw_cry_recall,
            "non_cry_specificity": raw_non_cry_specificity,
            "balanced_accuracy": raw_balanced_accuracy,
            "mean_abs_delta_to_reference": raw_mean_abs_delta,
        },
        "search_space": {
            "highpass_values": highpass_values,
            "lowpass_values": lowpass_values,
            "target_rms_values": target_rms_values,
            "max_gain_db_values": max_gain_db_values,
            "candidate_count": total_candidates,
        },
        "best_candidate": asdict(best),
        "top_10": [asdict(row) for row in candidates[:10]],
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Loaded {len(cry_examples)} cry and {len(non_cry_examples)} non_cry examples")
    print(
        "Raw baseline "
        f"balanced_accuracy={raw_balanced_accuracy:.4f} "
        f"mean_abs_delta_to_reference={raw_mean_abs_delta:.4f}"
    )
    print(
        "Best candidate "
        f"hp={best.highpass_hz:.0f} "
        f"lp={best.lowpass_hz:.0f} "
        f"target_rms={best.target_rms:.2f} "
        f"max_gain_db={best.max_gain_db:.0f} "
        f"balanced_accuracy={best.balanced_accuracy:.4f} "
        f"precision={best.precision:.4f} "
        f"mean_abs_delta_to_reference={best.mean_abs_delta_to_reference:.4f}"
    )
    print(f"Wrote {candidates_csv}")
    print(f"Wrote {summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
