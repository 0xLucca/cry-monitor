#!/usr/bin/env python3
"""Send exact host-quantized v3 features to TFLite Micro over serial."""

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
ML_DIR = REPO_ROOT / "ml" / "esp32_trigger_model"
ARTIFACT_DIR = ML_DIR / "artifacts" / "fixed_v3_hard_negative_finetune"
SERIAL_DIR = PROTOTYPE_DIR.parent / "audio-ml-inference-serial"
sys.path.insert(0, str(ML_DIR))
sys.path.insert(0, str(SERIAL_DIR))

from esp32_trigger.data import _build_log_mel_fn  # noqa: E402
from run_serial_inference import SerialInferenceClient  # noqa: E402


def read_trigger_window(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getframerate() != 16_000 or wav_file.getnchannels() != 1 or wav_file.getsampwidth() != 2:
            raise ValueError(f"Expected 16 kHz mono PCM16: {path}")
        pcm = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype="<i2").copy()
    if len(pcm) < 16_000:
        raise ValueError(f"Expected at least 16000 samples: {path}")
    return pcm[:16_000].astype(np.float32) / np.float32(32768.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()

    config = yaml.safe_load((ARTIFACT_DIR / "resolved_config.yaml").read_text(encoding="utf-8"))
    frontend = _build_log_mel_fn(config)
    host = tf.lite.Interpreter(model_path=str(ARTIFACT_DIR / "cry_trigger_int8.tflite"))
    host.allocate_tensors()
    input_detail = host.get_input_details()[0]
    output_detail = host.get_output_details()[0]
    input_scale, input_zero_point = input_detail["quantization"]
    output_scale, output_zero_point = output_detail["quantization"]

    log_path = PROTOTYPE_DIR / "serial_session.log"
    log_path.write_text("", encoding="utf-8")
    client = SerialInferenceClient(args.port, 115200, 30.0, log_path)
    results = []
    try:
        ready = client.wait_for_ready()
        for index, path in enumerate(args.inputs):
            audio = read_trigger_window(path.resolve())
            features = frontend(tf.convert_to_tensor(audio)).numpy()[np.newaxis, ...]
            quantized = np.clip(
                np.rint(features / input_scale + input_zero_point), -128, 127
            ).astype(np.int8)
            host.set_tensor(input_detail["index"], quantized)
            host.invoke()
            host_int8 = int(host.get_tensor(output_detail["index"]).reshape(-1)[0])
            host_score = float((host_int8 - output_zero_point) * output_scale)
            device = client.infer(f"capture_{index}", quantized)
            device_score = float(device["output_score"])
            results.append(
                {
                    "path": str(path.resolve()),
                    "host_score": host_score,
                    "device_score": device_score,
                    "absolute_error": abs(host_score - device_score),
                }
            )
    finally:
        client.close()

    summary = {
        "device_ready": ready,
        "results": results,
        "max_absolute_error": max(item["absolute_error"] for item in results),
        "mean_absolute_error": float(np.mean([item["absolute_error"] for item in results])),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
