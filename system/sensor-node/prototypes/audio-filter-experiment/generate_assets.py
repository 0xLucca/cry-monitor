#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import librosa
import numpy as np
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[4]
ML_ROOT = REPO_ROOT / "ml" / "esp32_trigger_model"
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))
CONDITIONING_ROOT = REPO_ROOT / "system" / "sensor-node" / "prototypes" / "audio-input-conditioning"
if str(CONDITIONING_ROOT) not in sys.path:
    sys.path.insert(0, str(CONDITIONING_ROOT))

from esp32_trigger.frontend import center_crop_or_pad_pcm16, compute_frontend_features, load_frontend_config
from preprocess_rerecorded_dataset import build_sos, condition_audio


PROTOTYPE_DIR = Path(__file__).resolve().parent
GENERATED_DIR = PROTOTYPE_DIR / "generated"
CONFIG_PATH = REPO_ROOT / "ml" / "esp32_trigger_model" / "artifacts/trigger_v1" / "resolved_config.yaml"
MODEL_PATH = REPO_ROOT / "ml" / "esp32_trigger_model" / "artifacts/trigger_v1" / "cry_trigger_int8.tflite"

LOWPASS_HZ = 3200.0
TARGET_RMS = 0.16
MAX_GAIN_DB = 32.0
TARGET_PEAK = 0.98
PAD_LENGTH = 15


class HostModelRunner:
    def __init__(self, model_path: Path) -> None:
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


def load_pcm16(path: Path, sample_rate_hz: int) -> np.ndarray:
    audio, _ = librosa.load(path, sr=sample_rate_hz, mono=True)
    clipped = np.clip(audio, -1.0, 0.9999695)
    return np.round(clipped * 32768.0).astype(np.int16)


def load_float_audio(path: Path, sample_rate_hz: int) -> np.ndarray:
    audio, _ = librosa.load(path, sr=sample_rate_hz, mono=True)
    return np.asarray(audio, dtype=np.float32)


def append_pcm_array(lines: list[str], symbol: str, pcm: np.ndarray) -> None:
    lines.append(f"static const int16_t {symbol}[{pcm.shape[0]}] = {{")
    for offset in range(0, pcm.shape[0], 16):
        chunk = ", ".join(str(int(value)) for value in pcm[offset:offset + 16])
        lines.append(f"    {chunk},")
    lines.append("};")
    lines.append("")


def write_pcm_header(
    output_path: Path,
    original_pcm: np.ndarray,
    recorded_pcm: np.ndarray,
    expected_conditioned_center_pcm: np.ndarray,
    sample_rate_hz: int,
    original_source_name: str,
    recorded_source_name: str,
) -> None:
    lines = [
        "#ifndef AUDIO_FILTER_EXPERIMENT_ASSETS_H",
        "#define AUDIO_FILTER_EXPERIMENT_ASSETS_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define FILTER_EXPERIMENT_SAMPLE_RATE_HZ {sample_rate_hz}",
        "#define FILTER_EXPERIMENT_TRIMMED_DURATION_SECONDS 3",
        f"#define FILTER_EXPERIMENT_CONDITIONING_LOWPASS_HZ {int(LOWPASS_HZ)}",
        f"#define FILTER_EXPERIMENT_CONDITIONING_TARGET_RMS {TARGET_RMS:.8f}f",
        f"#define FILTER_EXPERIMENT_CONDITIONING_MAX_GAIN_DB {MAX_GAIN_DB:.8f}f",
        f"#define FILTER_EXPERIMENT_CONDITIONING_TARGET_PEAK {TARGET_PEAK:.8f}f",
        f"#define FILTER_EXPERIMENT_CONDITIONING_PAD_LENGTH {PAD_LENGTH}",
        f"#define FILTER_EXPERIMENT_REFERENCE_SOURCE_NAME \"{original_source_name}\"",
        f"#define FILTER_EXPERIMENT_RECORDED_SOURCE_NAME \"{recorded_source_name}\"",
        "",
    ]
    append_pcm_array(lines, "g_original_trimmed_3s_pcm", original_pcm)
    append_pcm_array(lines, "g_recorded_capture_trimmed_3s_pcm", recorded_pcm)
    append_pcm_array(lines, "g_expected_conditioned_center_1s_pcm", expected_conditioned_center_pcm)
    lines.append("#endif  /* AUDIO_FILTER_EXPERIMENT_ASSETS_H */")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the paired audio fixture for the conditioning experiment.")
    parser.add_argument("--original-wav", required=True, type=Path)
    parser.add_argument("--recorded-wav", required=True, type=Path)
    args = parser.parse_args()
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    config = load_frontend_config(CONFIG_PATH)
    sample_rate_hz = config.sample_rate_hz
    model_runner = HostModelRunner(MODEL_PATH)

    original_pcm = load_pcm16(args.original_wav, sample_rate_hz)[: sample_rate_hz * 3]
    recorded_pcm = load_pcm16(args.recorded_wav, sample_rate_hz)[: sample_rate_hz * 3]
    recorded_audio = load_float_audio(args.recorded_wav, sample_rate_hz)[: sample_rate_hz * 3]

    highpass_sos, lowpass_sos = build_sos(
        sample_rate_hz=sample_rate_hz,
        highpass_hz=0.0,
        highpass_order=2,
        lowpass_hz=LOWPASS_HZ,
        lowpass_order=4,
    )
    conditioned_audio, conditioned_gain_db = condition_audio(
        recorded_audio,
        highpass_sos=highpass_sos,
        lowpass_sos=lowpass_sos,
        target_rms=TARGET_RMS,
        max_gain_db=MAX_GAIN_DB,
        target_peak=TARGET_PEAK,
    )
    conditioned_pcm = np.round(np.clip(conditioned_audio, -1.0, 0.9999695) * 32768.0).astype(np.int16)
    expected_conditioned_center_pcm = center_crop_or_pad_pcm16(conditioned_pcm, config.input_samples)

    output_header = GENERATED_DIR / "filter_experiment_assets.h"
    write_pcm_header(
        output_header,
        original_pcm=original_pcm,
        recorded_pcm=recorded_pcm,
        expected_conditioned_center_pcm=expected_conditioned_center_pcm,
        sample_rate_hz=sample_rate_hz,
        original_source_name=args.original_wav.name,
        recorded_source_name=args.recorded_wav.name,
    )

    original_features = compute_frontend_features(
        center_crop_or_pad_pcm16(original_pcm, config.input_samples),
        config,
    )
    recorded_features = compute_frontend_features(
        center_crop_or_pad_pcm16(recorded_pcm, config.input_samples),
        config,
    )
    conditioned_features = compute_frontend_features(
        expected_conditioned_center_pcm,
        config,
    )

    summary = {
        "sample_rate_hz": sample_rate_hz,
        "trimmed_duration_seconds": 3,
        "reference_source": str(args.original_wav),
        "recorded_source": str(args.recorded_wav),
        "conditioning": {
            "highpass_hz": 0.0,
            "lowpass_hz": LOWPASS_HZ,
            "target_rms": TARGET_RMS,
            "max_gain_db": MAX_GAIN_DB,
            "target_peak": TARGET_PEAK,
            "pad_length": PAD_LENGTH,
        },
        "reference_mean": float(original_features["mean"]),
        "reference_std": float(original_features["std"]),
        "reference_score": model_runner.run(original_features["normalized_log_mel"]),
        "recorded_mean": float(recorded_features["mean"]),
        "recorded_std": float(recorded_features["std"]),
        "recorded_score": model_runner.run(recorded_features["normalized_log_mel"]),
        "conditioned_mean": float(conditioned_features["mean"]),
        "conditioned_std": float(conditioned_features["std"]),
        "conditioned_score": model_runner.run(conditioned_features["normalized_log_mel"]),
        "conditioned_gain_db": conditioned_gain_db,
    }
    (GENERATED_DIR / "filter_experiment_assets.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"Wrote {output_header}")
    print(f"Wrote {GENERATED_DIR / 'filter_experiment_assets.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
