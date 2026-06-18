#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from esp32_trigger.frontend import (
    center_crop_or_pad_pcm16,
    compute_frontend_features,
    find_latest_capture,
    load_frontend_config,
    read_pcm16_mono_wav,
)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "default.yaml"
DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "frontend_artifacts"
DEFAULT_FIXTURE_WAV = DEFAULT_ARTIFACTS_DIR / "esp32_capture_fixture.wav"
DEFAULT_CAPTURE_DIR = (
    Path(__file__).resolve().parents[1]
    / "system"
    / "sensor-node"
    / "prototypes"
    / "audio-wifi-capture"
    / "captures"
)


def compute_tensorflow_frontend(pcm_samples: np.ndarray, config) -> dict[str, np.ndarray | float]:
    audio = tf.convert_to_tensor(pcm_samples.astype(np.float32) / np.float32(32768.0))
    mel_matrix = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=config.num_mel_bins,
        num_spectrogram_bins=config.spectrogram_bins,
        sample_rate=config.sample_rate_hz,
        lower_edge_hertz=config.lower_hz,
        upper_edge_hertz=config.upper_hz,
    )
    stft = tf.signal.stft(
        audio,
        frame_length=config.frame_length,
        frame_step=config.frame_step,
        fft_length=config.fft_length,
        window_fn=tf.signal.hann_window,
        pad_end=False,
    )
    spectrogram = tf.abs(stft)
    mel = tf.matmul(tf.square(spectrogram), mel_matrix)
    raw_log_mel = tf.math.log(mel + 1e-6)
    mean = tf.reduce_mean(raw_log_mel)
    std = tf.math.reduce_std(raw_log_mel)
    normalized_log_mel = (raw_log_mel - mean) / (std + 1e-6)

    return {
        "mel_weight_matrix": mel_matrix.numpy().astype(np.float32),
        "raw_log_mel": raw_log_mel.numpy().astype(np.float32),
        "normalized_log_mel": normalized_log_mel.numpy().astype(np.float32),
        "mean": float(mean.numpy()),
        "std": float(std.numpy()),
    }


def summarize_difference(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    diff = candidate - reference
    return {
        "mae": float(np.mean(np.abs(diff), dtype=np.float32)),
        "max_abs_error": float(np.max(np.abs(diff))),
    }


def resolve_fixture_path(args) -> tuple[Path, np.ndarray]:
    config = load_frontend_config(args.config)

    if args.fixture_wav:
        fixture_path = Path(args.fixture_wav).resolve()
        pcm_samples = read_pcm16_mono_wav(fixture_path, config.sample_rate_hz)
        if pcm_samples.shape[0] != config.input_samples:
            raise ValueError(
                f"Fixture WAV must already be {config.input_samples} samples; got {pcm_samples.shape[0]}"
            )
        return fixture_path, pcm_samples

    if DEFAULT_FIXTURE_WAV.exists():
        fixture_path = DEFAULT_FIXTURE_WAV.resolve()
        pcm_samples = read_pcm16_mono_wav(fixture_path, config.sample_rate_hz)
        return fixture_path, pcm_samples

    capture_path = (
        Path(args.capture_wav).resolve()
        if args.capture_wav
        else find_latest_capture(args.captures_dir).resolve()
    )
    capture_samples = read_pcm16_mono_wav(capture_path, config.sample_rate_hz)
    return capture_path, center_crop_or_pad_pcm16(capture_samples, config.input_samples)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare the exported NumPy frontend against the exact TensorFlow frontend on the same fixture."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Frontend/training configuration YAML.",
    )
    parser.add_argument(
        "--fixture-wav",
        default="",
        help="Optional 1.0 s PCM16/16 kHz fixture WAV. Defaults to frontend_artifacts/esp32_capture_fixture.wav when present.",
    )
    parser.add_argument(
        "--capture-wav",
        default="",
        help="Optional raw capture WAV used only when a pre-cropped fixture WAV is not provided.",
    )
    parser.add_argument(
        "--captures-dir",
        default=str(DEFAULT_CAPTURE_DIR),
        help="Directory searched when both --fixture-wav and --capture-wav are omitted.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_ARTIFACTS_DIR / "tensorflow_check"),
        help="Directory for TensorFlow comparison artifacts.",
    )
    args = parser.parse_args()

    config = load_frontend_config(args.config)
    source_path, fixture_pcm = resolve_fixture_path(args)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    numpy_frontend = compute_frontend_features(fixture_pcm, config)
    tensorflow_frontend = compute_tensorflow_frontend(fixture_pcm, config)

    summary = {
        "fixture_source": str(source_path),
        "tensor_shape": list(tensorflow_frontend["normalized_log_mel"].shape) + [1],
        "mel_matrix": summarize_difference(
            np.asarray(numpy_frontend["mel_weight_matrix"], dtype=np.float32),
            np.asarray(tensorflow_frontend["mel_weight_matrix"], dtype=np.float32),
        ),
        "raw_log_mel": summarize_difference(
            np.asarray(numpy_frontend["raw_log_mel"], dtype=np.float32),
            np.asarray(tensorflow_frontend["raw_log_mel"], dtype=np.float32),
        ),
        "normalized_log_mel": summarize_difference(
            np.asarray(numpy_frontend["normalized_log_mel"], dtype=np.float32),
            np.asarray(tensorflow_frontend["normalized_log_mel"], dtype=np.float32),
        ),
        "mean_abs_error": float(abs(float(numpy_frontend["mean"]) - float(tensorflow_frontend["mean"]))),
        "std_abs_error": float(abs(float(numpy_frontend["std"]) - float(tensorflow_frontend["std"]))),
    }

    np.savetxt(
        output_dir / "tensorflow_raw_log_mel.csv",
        np.asarray(tensorflow_frontend["raw_log_mel"], dtype=np.float32),
        delimiter=",",
        fmt="%.10f",
    )
    np.savetxt(
        output_dir / "tensorflow_normalized_log_mel.csv",
        np.asarray(tensorflow_frontend["normalized_log_mel"], dtype=np.float32),
        delimiter=",",
        fmt="%.10f",
    )
    np.savetxt(
        output_dir / "tensorflow_mel_filterbank.csv",
        np.asarray(tensorflow_frontend["mel_weight_matrix"], dtype=np.float32),
        delimiter=",",
        fmt="%.10f",
    )
    (output_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
