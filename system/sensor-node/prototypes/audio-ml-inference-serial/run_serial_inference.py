#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import serial
import tensorflow as tf


REPO_ROOT = Path(__file__).resolve().parents[4]
ML_ROOT = REPO_ROOT / "ml" / "esp32_trigger_model"
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from esp32_trigger.frontend import center_crop_or_pad_pcm16, compute_frontend_features, load_frontend_config


DEFAULT_MODEL_DIR = ML_ROOT / "artifacts/trigger_v1"
DEFAULT_CONFIG_PATH = DEFAULT_MODEL_DIR / "resolved_config.yaml"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "comparison-serial"
DEFAULT_THRESHOLD_PATH = DEFAULT_MODEL_DIR / "threshold_selection.json"

GROUND_TRUTH_LABELS = {
    "cry": 1,
    "non_cry": 0,
}


def parse_kv_line(line: str) -> dict[str, str]:
    parts = line.strip().split()
    values: dict[str, str] = {}
    for token in parts[1:]:
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        values[key] = value
    return values


def sanitize_sample_id(path: Path, index: int) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", path.stem).strip("_")
    if not stem:
        stem = f"sample_{index:04d}"
    return f"{index:04d}_{stem[:40]}"


def collect_wav_paths(items: list[str]) -> list[Path]:
    wav_paths: list[Path] = []
    seen_paths: set[Path] = set()

    def add_path(path: Path) -> None:
        resolved = path.resolve()
        if resolved in seen_paths:
            return
        seen_paths.add(resolved)
        wav_paths.append(resolved)

    for item in items:
        path = Path(item)
        if any(char in item for char in "*?[]"):
            for match in sorted(REPO_ROOT.glob(item)):
                if match.is_file() and match.suffix.lower() == ".wav":
                    add_path(match)
            continue

        resolved = path.resolve()
        if resolved.is_dir():
            for wav_path in sorted(resolved.rglob("*.wav")):
                add_path(wav_path)
            continue

        if resolved.is_file() and resolved.suffix.lower() == ".wav":
            add_path(resolved)
            continue

        raise FileNotFoundError(f"Unsupported input path: {item}")

    return wav_paths


def load_wav_as_pcm16(path: Path, sample_rate_hz: int) -> np.ndarray:
    audio, _ = librosa.load(path, sr=sample_rate_hz, mono=True)
    clipped = np.clip(audio, -1.0, 0.9999695)
    return np.round(clipped * 32768.0).astype(np.int16)


def load_threshold(path: Path) -> float:
    data = json.loads(path.read_text(encoding="utf-8"))
    return float(data["recommended_trigger_threshold"]["threshold"])


def infer_ground_truth(path: Path) -> int | None:
    parent_name = path.parent.name.lower()
    return GROUND_TRUTH_LABELS.get(parent_name)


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
        tensor = np.asarray(normalized_log_mel, dtype=np.float32).reshape(1, 98, 32, 1)
        quantized = np.round(tensor / self.input_scale + self.input_zero_point)
        return np.clip(quantized, -128, 127).astype(np.int8)

    def run(self, quantized_input: np.ndarray) -> dict[str, float | int | str]:
        self.interpreter.set_tensor(self.input_details["index"], quantized_input)
        self.interpreter.invoke()
        output_quantized = int(self.interpreter.get_tensor(self.output_details["index"]).reshape(-1)[0])
        output_score = float((output_quantized - self.output_zero_point) * self.output_scale)
        return {
            "output_int8": output_quantized,
            "output_score": output_score,
            "predicted_label": "cry" if output_score >= self.threshold else "non_cry",
        }


class SerialInferenceClient:
    def __init__(self, port: str, baud: int, timeout_seconds: float, raw_log_path: Path) -> None:
        self.port = port
        self.baud = baud
        self.timeout_seconds = timeout_seconds
        self.raw_log_path = raw_log_path
        self.serial = serial.Serial(baudrate=baud, timeout=0.2, write_timeout=5)
        self.serial.dtr = False
        self.serial.rts = False
        self.serial.port = port
        self.serial.open()
        self.ready: dict[str, str] | None = None
        self._reset_target()

    def close(self) -> None:
        self.serial.close()

    def _reset_target(self) -> None:
        self.serial.setDTR(False)
        self.serial.setRTS(False)
        time.sleep(0.2)
        self.serial.reset_input_buffer()
        self.serial.setDTR(True)
        self.serial.setRTS(True)

    def _log_line(self, line: str) -> None:
        with self.raw_log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def _readline(self) -> str | None:
        raw = self.serial.readline()
        if not raw:
            return None
        line = raw.decode("utf-8", errors="replace").strip()
        if line:
            self._log_line(line)
        return line or None

    def wait_for_ready(self) -> dict[str, str]:
        deadline = time.time() + self.timeout_seconds
        while time.time() < deadline:
            line = self._readline()
            if line is None:
                continue
            if line.startswith("MODEL_READY "):
                self.ready = parse_kv_line(line)
                return self.ready
        raise TimeoutError(f"Timed out waiting for MODEL_READY on {self.port}")

    def _wait_for_input_ready(self, sample_id: str) -> None:
        deadline = time.time() + self.timeout_seconds
        while time.time() < deadline:
            line = self._readline()
            if line is None:
                continue
            if line.startswith("MODEL_INPUT_READY "):
                values = parse_kv_line(line)
                if values.get("sample_id") == sample_id:
                    return
            if line.startswith("MODEL_ERROR "):
                values = parse_kv_line(line)
                if values.get("sample_id") == sample_id:
                    raise RuntimeError(
                        f"Device rejected input for {sample_id}: {values.get('reason', 'unknown')}"
                    )
        raise TimeoutError(f"Timed out waiting for MODEL_INPUT_READY for {sample_id}")

    def infer(self, sample_id: str, quantized_tensor: np.ndarray) -> dict[str, str]:
        matrix = quantized_tensor.reshape(98, 32)
        self.serial.write(f"INFER sample_id={sample_id}\n".encode("utf-8"))
        self.serial.flush()
        self._wait_for_input_ready(sample_id)
        for row_index, row in enumerate(matrix):
            payload = ",".join(str(int(value)) for value in row)
            self.serial.write(f"ROW {row_index},{payload}\n".encode("utf-8"))
            if (row_index % 4) == 3:
                self.serial.flush()
                time.sleep(0.01)
        self.serial.write(b"END\n")
        self.serial.flush()

        deadline = time.time() + self.timeout_seconds
        while time.time() < deadline:
            line = self._readline()
            if line is None:
                continue
            if line.startswith("MODEL_RESULT "):
                values = parse_kv_line(line)
                if values.get("sample_id") == sample_id:
                    return values
            if line.startswith("MODEL_ERROR "):
                values = parse_kv_line(line)
                if values.get("sample_id") == sample_id:
                    error_details = values.get("reason", "unknown")
                    if "row_index" in values:
                        error_details += f" row_index={values['row_index']}"
                    if "line" in values:
                        error_details += f" line={values['line']}"
                    raise RuntimeError(f"Device inference failed for {sample_id}: {error_details}")
        raise TimeoutError(f"Timed out waiting for MODEL_RESULT for {sample_id}")


def build_sample_result(
    sample_path: Path,
    sample_id: str,
    ground_truth: int | None,
    host_result: dict[str, float | int | str],
    device_result: dict[str, str],
) -> dict[str, object]:
    device_score = float(device_result["output_score"])
    device_int8 = int(device_result["output_int8"])
    device_label = device_result["predicted_label"]
    host_score = float(host_result["output_score"])
    host_int8 = int(host_result["output_int8"])
    host_label = str(host_result["predicted_label"])

    result: dict[str, object] = {
        "sample_id": sample_id,
        "wav_path": str(sample_path),
        "ground_truth": ground_truth,
        "host_output_int8": host_int8,
        "host_output_score": host_score,
        "host_predicted_label": host_label,
        "device_output_int8": device_int8,
        "device_output_score": device_score,
        "device_predicted_label": device_label,
        "score_abs_error": abs(device_score - host_score),
        "int8_delta": device_int8 - host_int8,
        "label_match": device_label == host_label,
    }

    if ground_truth is not None:
        result["ground_truth_label"] = "cry" if ground_truth == 1 else "non_cry"
        result["host_matches_ground_truth"] = int((host_label == "cry") == (ground_truth == 1))
        result["device_matches_ground_truth"] = int((device_label == "cry") == (ground_truth == 1))

    return result


def write_summary(output_dir: Path, results: list[dict[str, object]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if not results:
        return

    summary = {
        "sample_count": len(results),
        "label_match_count": int(sum(1 for item in results if item["label_match"])),
        "label_match_rate": float(sum(1 for item in results if item["label_match"]) / len(results)),
        "max_score_abs_error": float(max(float(item["score_abs_error"]) for item in results)),
        "mean_score_abs_error": float(
            sum(float(item["score_abs_error"]) for item in results) / len(results)
        ),
    }

    labeled = [item for item in results if item.get("ground_truth") is not None]
    if labeled:
        summary["ground_truth_sample_count"] = len(labeled)
        summary["host_ground_truth_accuracy"] = float(
            sum(int(item["host_matches_ground_truth"]) for item in labeled) / len(labeled)
        )
        summary["device_ground_truth_accuracy"] = float(
            sum(int(item["device_matches_ground_truth"]) for item in labeled) / len(labeled)
        )

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    with (output_dir / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert WAV files to the trained cry-trigger model input, run the same int8 model on the host, "
        "send the quantized tensor to the ESP32 over serial, and compare the scores."
    )
    parser.add_argument("--port", required=True, help="Serial port exposed by the ESP32 board")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
    parser.add_argument(
        "--model-dir",
        default=str(DEFAULT_MODEL_DIR),
        help="Directory that contains cry_trigger_int8.tflite and threshold_selection.json",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Frontend config YAML aligned to the trained model",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for JSON, CSV, and raw serial logs",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=20.0,
        help="Timeout for device ready and per-sample inference responses",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="WAV files, directories, or glob patterns to evaluate",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_log_path = output_dir / "serial_session.log"
    raw_log_path.write_text("", encoding="utf-8")

    model_dir = Path(args.model_dir).resolve()
    config = load_frontend_config(Path(args.config).resolve())
    threshold = load_threshold(model_dir / "threshold_selection.json")
    model_runner = HostModelRunner(model_dir / "cry_trigger_int8.tflite", threshold)
    wav_paths = collect_wav_paths(args.inputs)

    if not wav_paths:
        raise FileNotFoundError("No WAV files found from the provided inputs")

    client = SerialInferenceClient(args.port, args.baud, args.timeout_seconds, raw_log_path)
    try:
        ready = client.wait_for_ready()
        ready_input_scale = float(ready["input_scale"])
        ready_input_zero_point = int(ready["input_zero_point"])
        ready_output_scale = float(ready["output_scale"])
        ready_output_zero_point = int(ready["output_zero_point"])

        if abs(ready_input_scale - float(model_runner.input_scale)) > 1e-9:
            raise RuntimeError("Device input scale does not match host model input scale")
        if ready_input_zero_point != int(model_runner.input_zero_point):
            raise RuntimeError("Device input zero point does not match host model input zero point")
        if abs(ready_output_scale - float(model_runner.output_scale)) > 1e-9:
            raise RuntimeError("Device output scale does not match host model output scale")
        if ready_output_zero_point != int(model_runner.output_zero_point):
            raise RuntimeError("Device output zero point does not match host model output zero point")

        results: list[dict[str, object]] = []
        for index, wav_path in enumerate(wav_paths):
            sample_id = sanitize_sample_id(wav_path, index)
            pcm_samples = load_wav_as_pcm16(wav_path, config.sample_rate_hz)
            fixture = center_crop_or_pad_pcm16(pcm_samples, config.input_samples)
            frontend = compute_frontend_features(fixture, config)
            quantized_tensor = model_runner.quantize_input(frontend["normalized_log_mel"])
            host_result = model_runner.run(quantized_tensor)
            device_result = client.infer(sample_id, quantized_tensor)
            ground_truth = infer_ground_truth(wav_path)

            result = build_sample_result(wav_path, sample_id, ground_truth, host_result, device_result)
            results.append(result)
            print(json.dumps(result, indent=2))

        write_summary(output_dir, results)
    finally:
        client.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
