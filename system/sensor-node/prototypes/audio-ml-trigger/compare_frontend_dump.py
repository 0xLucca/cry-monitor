#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_REFERENCE_DIR = (
    Path(__file__).resolve().parents[4] / "ml" / "esp32_trigger_model" / "frontend_artifacts"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "comparison"


def load_matrix_csv(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", dtype=np.float32)


def parse_dump_matrix(lines: list[str], begin_marker: str, end_marker: str) -> np.ndarray:
    start_index = None
    end_index = None

    for index, line in enumerate(lines):
        if line.startswith(begin_marker):
            start_index = index + 1
        if line.startswith(end_marker):
            end_index = index
            break

    if start_index is None or end_index is None or end_index <= start_index:
        raise ValueError(f"Could not find matrix block {begin_marker} ... {end_marker}")

    rows = []
    for line in lines[start_index:end_index]:
        if not line.startswith("FRAME "):
            continue

        _, payload = line.split(",", 1)
        rows.append([float(value) for value in payload.split(",")])

    return np.asarray(rows, dtype=np.float32)


def parse_dump_stats(lines: list[str]) -> dict[str, float]:
    for line in lines:
        if line.startswith("FRONTEND_STATS "):
            parts = line.strip().split()
            values = {}
            for part in parts[1:]:
                key, value = part.split("=", 1)
                values[key] = float(value)
            return values
    raise ValueError("FRONTEND_STATS line not found")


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare an ESP32 frontend dump against the Python reference.")
    parser.add_argument("--dump", required=True, help="Path to the serial monitor log that contains the frontend dump.")
    parser.add_argument(
        "--reference-dir",
        default=str(DEFAULT_REFERENCE_DIR),
        help="Directory created by frontend_reference.py.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for comparison outputs.",
    )
    args = parser.parse_args()

    dump_path = Path(args.dump).resolve()
    reference_dir = Path(args.reference_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    lines = dump_path.read_text(encoding="utf-8").splitlines()
    esp32_raw = parse_dump_matrix(lines, "FRONTEND_RAW_LOG_MEL_BEGIN", "FRONTEND_RAW_LOG_MEL_END")
    esp32_normalized = parse_dump_matrix(
        lines,
        "FRONTEND_NORMALIZED_LOG_MEL_BEGIN",
        "FRONTEND_NORMALIZED_LOG_MEL_END",
    )
    esp32_stats = parse_dump_stats(lines)

    reference_raw = load_matrix_csv(reference_dir / "raw_log_mel.csv")
    reference_normalized = load_matrix_csv(reference_dir / "normalized_log_mel.csv")
    reference_metadata = json.loads((reference_dir / "frontend_metadata.json").read_text(encoding="utf-8"))

    raw_diff = esp32_raw - reference_raw
    normalized_diff = esp32_normalized - reference_normalized

    summary = {
        "raw_shape": list(esp32_raw.shape),
        "normalized_shape": list(esp32_normalized.shape),
        "reference_shape": list(reference_normalized.shape),
        "raw_mae": float(np.mean(np.abs(raw_diff), dtype=np.float32)),
        "raw_max_abs_error": float(np.max(np.abs(raw_diff))),
        "normalized_mae": float(np.mean(np.abs(normalized_diff), dtype=np.float32)),
        "normalized_max_abs_error": float(np.max(np.abs(normalized_diff))),
        "esp32_mean": esp32_stats["mean"],
        "esp32_std": esp32_stats["std"],
        "reference_mean": float(reference_metadata["mean"]),
        "reference_std": float(reference_metadata["std"]),
    }

    np.savetxt(output_dir / "esp32_raw_log_mel.csv", esp32_raw, delimiter=",", fmt="%.10f")
    np.savetxt(output_dir / "esp32_normalized_log_mel.csv", esp32_normalized, delimiter=",", fmt="%.10f")
    np.savetxt(output_dir / "raw_diff.csv", raw_diff, delimiter=",", fmt="%.10f")
    np.savetxt(output_dir / "normalized_diff.csv", normalized_diff, delimiter=",", fmt="%.10f")
    render_heatmap(output_dir / "raw_diff.png", raw_diff, "Raw log-mel difference")
    render_heatmap(output_dir / "normalized_diff.png", normalized_diff, "Normalized log-mel difference")
    (output_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
