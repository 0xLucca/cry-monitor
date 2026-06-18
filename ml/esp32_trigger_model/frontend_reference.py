#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from esp32_trigger.frontend import (
    center_crop_or_pad_pcm16,
    compute_frontend_features,
    find_latest_capture,
    load_frontend_config,
    read_pcm16_mono_wav,
    tf_linear_to_mel_weight_matrix,
    write_pcm16_mono_wav,
)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "default.yaml"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "frontend_artifacts"
DEFAULT_CAPTURE_DIR = (
    Path(__file__).resolve().parents[2]
    / "system"
    / "sensor-node"
    / "prototypes"
    / "audio-wifi-capture"
    / "captures"
)
DEFAULT_GENERATED_DIR = (
    Path(__file__).resolve().parents[2]
    / "system"
    / "sensor-node"
    / "prototypes"
    / "audio-ml-trigger"
    / "generated"
)
FIXTURE_HEADER_NAME = "frontend_fixture.h"
MEL_HEADER_NAME = "mel_filterbank.h"


def write_matrix_csv(path: Path, matrix: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        for row in matrix:
            writer.writerow(f"{float(value):.10f}" for value in row)


def write_vector_csv(path: Path, vector: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow("value")
        for value in vector:
            writer.writerow([int(value)])


def render_heatmap(path: Path, matrix: np.ndarray, title: str) -> None:
    figure, axis = plt.subplots(figsize=(10, 4))
    image = axis.imshow(matrix.T, aspect="auto", origin="lower", interpolation="nearest")
    axis.set_title(title)
    axis.set_xlabel("Frame")
    axis.set_ylabel("Mel bin")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def format_c_float(value: float) -> str:
    return f"{float(value):.10f}f"


def write_fixture_header(path: Path, pcm_samples: np.ndarray, capture_source: Path) -> None:
    lines = [
        "#ifndef AUDIO_ML_TRIGGER_FRONTEND_FIXTURE_H",
        "#define AUDIO_ML_TRIGGER_FRONTEND_FIXTURE_H",
        "",
        "#include <stdint.h>",
        "",
        f"// Generated from {capture_source.name} via frontend_reference.py",
        f"static const int16_t g_frontend_fixture_pcm[{pcm_samples.shape[0]}] = {{",
    ]

    for offset in range(0, pcm_samples.shape[0], 16):
        chunk = ", ".join(str(int(value)) for value in pcm_samples[offset:offset + 16])
        lines.append(f"    {chunk},")

    lines.extend(
        [
            "};",
            "",
            "#endif  /* AUDIO_ML_TRIGGER_FRONTEND_FIXTURE_H */",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_mel_header(path: Path, mel_weight_matrix: np.ndarray) -> None:
    mel_by_bin = mel_weight_matrix.T
    lines = [
        "#ifndef AUDIO_ML_TRIGGER_MEL_FILTERBANK_H",
        "#define AUDIO_ML_TRIGGER_MEL_FILTERBANK_H",
        "",
        "#include <stdint.h>",
        "",
        f"static const float g_frontend_mel_filterbank[{mel_by_bin.shape[0]}][{mel_by_bin.shape[1]}] = {{",
    ]

    for mel_index, row in enumerate(mel_by_bin):
        row_values = ", ".join(format_c_float(value) for value in row)
        suffix = "," if mel_index < mel_by_bin.shape[0] - 1 else ""
        lines.append(f"    {{{row_values}}}{suffix}")

    lines.extend(
        [
            "};",
            "",
            "#endif  /* AUDIO_ML_TRIGGER_MEL_FILTERBANK_H */",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a fixed ESP32 frontend fixture, reference tensors, and C headers."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Frontend/training configuration YAML.",
    )
    parser.add_argument(
        "--capture-wav",
        default="",
        help="Optional path to a captured ESP32 WAV. Defaults to the newest audio-wifi-capture WAV.",
    )
    parser.add_argument(
        "--captures-dir",
        default=str(DEFAULT_CAPTURE_DIR),
        help="Directory searched when --capture-wav is omitted.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for reference artifacts.",
    )
    parser.add_argument(
        "--generated-dir",
        default=str(DEFAULT_GENERATED_DIR),
        help="Directory for generated prototype headers.",
    )
    args = parser.parse_args()

    config = load_frontend_config(args.config)
    output_dir = Path(args.output_dir).resolve()
    generated_dir = Path(args.generated_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_dir.mkdir(parents=True, exist_ok=True)

    capture_path = (
        Path(args.capture_wav).resolve()
        if args.capture_wav
        else find_latest_capture(args.captures_dir).resolve()
    )

    capture_samples = read_pcm16_mono_wav(capture_path, config.sample_rate_hz)
    fixture_pcm = center_crop_or_pad_pcm16(capture_samples, config.input_samples)
    mel_weight_matrix = tf_linear_to_mel_weight_matrix(config)
    frontend = compute_frontend_features(fixture_pcm, config, mel_weight_matrix)

    fixture_wav_path = output_dir / "esp32_capture_fixture.wav"
    fixture_pcm_path = output_dir / "esp32_capture_fixture_pcm16.csv"
    raw_log_mel_path = output_dir / "raw_log_mel.csv"
    normalized_log_mel_path = output_dir / "normalized_log_mel.csv"
    mel_csv_path = output_dir / "mel_filterbank.csv"
    metadata_path = output_dir / "frontend_metadata.json"
    raw_heatmap_path = output_dir / "raw_log_mel.png"
    normalized_heatmap_path = output_dir / "normalized_log_mel.png"

    write_pcm16_mono_wav(fixture_wav_path, fixture_pcm, config.sample_rate_hz)
    write_vector_csv(fixture_pcm_path, fixture_pcm)
    write_matrix_csv(raw_log_mel_path, frontend["raw_log_mel"])
    write_matrix_csv(normalized_log_mel_path, frontend["normalized_log_mel"])
    write_matrix_csv(mel_csv_path, frontend["mel_weight_matrix"])
    render_heatmap(raw_heatmap_path, frontend["raw_log_mel"], "Raw log-mel")
    render_heatmap(normalized_heatmap_path, frontend["normalized_log_mel"], "Normalized log-mel")

    metadata = {
        "capture_source": str(capture_path),
        "fixture_wav": str(fixture_wav_path),
        "sample_rate_hz": config.sample_rate_hz,
        "clip_duration_s": config.clip_duration_s,
        "input_samples": config.input_samples,
        "frame_length": config.frame_length,
        "frame_step": config.frame_step,
        "fft_length": config.fft_length,
        "spectrogram_bins": config.spectrogram_bins,
        "num_mel_bins": config.num_mel_bins,
        "lower_hz": config.lower_hz,
        "upper_hz": config.upper_hz,
        "tensor_shape": [config.frame_count, config.num_mel_bins, 1],
        "architecture": "tiny_cnn",
        "recommended_threshold": 0.15,
        "mean": frontend["mean"],
        "std": frontend["std"],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    write_fixture_header(generated_dir / FIXTURE_HEADER_NAME, fixture_pcm, capture_path)
    write_mel_header(generated_dir / MEL_HEADER_NAME, frontend["mel_weight_matrix"])

    print(f"Using capture: {capture_path}")
    print(f"Wrote fixture WAV: {fixture_wav_path}")
    print(f"Wrote metadata JSON: {metadata_path}")
    print(f"Wrote fixture header: {generated_dir / FIXTURE_HEADER_NAME}")
    print(f"Wrote mel header: {generated_dir / MEL_HEADER_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
