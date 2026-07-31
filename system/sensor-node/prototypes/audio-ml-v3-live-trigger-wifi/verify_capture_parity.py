#!/usr/bin/env python3
"""Compare an uploaded trigger window with the host v3 int8 inference path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import wave

import numpy as np
import tensorflow as tf
import yaml


PROTOTYPE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROTOTYPE_DIR.parents[3]
MODEL_PROJECT_DIR = REPO_ROOT / "ml" / "esp32_trigger_model"
DEFAULT_ARTIFACT_DIR = MODEL_PROJECT_DIR / "artifacts" / "fixed_v3_hard_negative_finetune"

sys.path.insert(0, str(MODEL_PROJECT_DIR))
from esp32_trigger.data import _build_log_mel_fn  # noqa: E402


def latest_capture(captures_dir: Path) -> Path:
    captures = sorted(captures_dir.glob("*.wav"), key=lambda path: path.stat().st_mtime)
    if not captures:
        raise FileNotFoundError(f"No WAV captures found under {captures_dir}")
    return captures[-1]


def read_pcm16_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getnchannels() != 1 or wav_file.getsampwidth() != 2:
            raise ValueError(f"Expected mono PCM16 WAV: {path}")
        sample_rate = wav_file.getframerate()
        samples = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype="<i2").copy()
    return samples, sample_rate


def run_int8_model(model_path: Path, features: np.ndarray) -> tuple[float, int]:
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    input_scale, input_zero_point = input_detail["quantization"]
    quantized = np.clip(
        np.rint(features / input_scale + input_zero_point), -128, 127
    ).astype(np.int8)
    interpreter.set_tensor(input_detail["index"], quantized)
    interpreter.invoke()
    output_quantized = int(interpreter.get_tensor(output_detail["index"]).reshape(-1)[0])
    output_scale, output_zero_point = output_detail["quantization"]
    output_score = (output_quantized - output_zero_point) * output_scale
    return float(output_score), output_quantized


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="?", type=Path, help="Triggered WAV; defaults to the latest capture")
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args()

    wav_path = (args.wav or latest_capture(PROTOTYPE_DIR / "captures")).resolve()
    metadata_path = wav_path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    esp32_metadata = metadata.get("esp32", metadata)
    pcm, sample_rate = read_pcm16_mono(wav_path)
    pre_trigger_samples = int(esp32_metadata["pre_trigger_samples"])
    inference_window_samples = 16_000
    if sample_rate != 16_000 or pre_trigger_samples < inference_window_samples:
        raise ValueError(
            "Expected 16 kHz and at least one second of pre-trigger audio, "
            f"got {sample_rate} Hz and {pre_trigger_samples} samples"
        )
    if len(pcm) < pre_trigger_samples:
        raise ValueError(f"Capture has only {len(pcm)} samples")

    artifact_dir = args.artifact_dir.resolve()
    config = yaml.safe_load((artifact_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
    frontend = _build_log_mel_fn(config)
    inference_start = pre_trigger_samples - inference_window_samples
    audio = pcm[inference_start:pre_trigger_samples].astype(np.float32) / np.float32(32768.0)
    features = frontend(tf.convert_to_tensor(audio)).numpy()[np.newaxis, ...]
    host_score, host_quantized = run_int8_model(artifact_dir / "cry_trigger_int8.tflite", features)
    board_score = float(
        esp32_metadata.get(
            "esp32_trigger_score",
            esp32_metadata.get("trigger_score"),
        )
    )
    absolute_error = abs(host_score - board_score)
    passed = absolute_error <= args.tolerance

    result = {
        "wav_path": str(wav_path),
        "pre_trigger_samples": pre_trigger_samples,
        "inference_start_sample": inference_start,
        "inference_end_sample": pre_trigger_samples,
        "board_score": board_score,
        "host_int8_score": host_score,
        "host_output_int8": host_quantized,
        "absolute_error": absolute_error,
        "tolerance": args.tolerance,
        "passed": passed,
    }
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
