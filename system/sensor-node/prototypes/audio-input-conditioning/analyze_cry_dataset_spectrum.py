#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
from scipy import signal


REPO_ROOT = Path(__file__).resolve().parents[4]
PROTOTYPE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = REPO_ROOT / "ml" / "datasets" / "esp32_trigger_dataset_normalized" / "cry"
DEFAULT_OUTPUT_DIR = PROTOTYPE_DIR / "generated" / "cry-spectrum-analysis"
DEFAULT_SUMMARY_JSON = DEFAULT_OUTPUT_DIR / "summary.json"
DEFAULT_PER_FILE_CSV = DEFAULT_OUTPUT_DIR / "per_file.csv"

ENERGY_QUANTILES = (0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99)
BANDS_HZ = (
    (0, 80),
    (80, 150),
    (150, 300),
    (300, 600),
    (600, 1200),
    (1200, 2000),
    (2000, 3200),
    (3200, 4000),
    (4000, 5000),
    (5000, 6500),
    (6500, 7600),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze cry dataset spectral energy distribution for filter design."
    )
    parser.add_argument(
        "--input-dir",
        default=str(DEFAULT_INPUT_DIR),
        help="Directory with normalized cry WAV files.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for analysis outputs.",
    )
    parser.add_argument(
        "--summary-json",
        default=str(DEFAULT_SUMMARY_JSON),
        help="Summary JSON output path.",
    )
    parser.add_argument(
        "--per-file-csv",
        default=str(DEFAULT_PER_FILE_CSV),
        help="Per-file CSV output path.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Sample rate expected for analysis.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional file limit for quick runs.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print progress while processing.",
    )
    return parser.parse_args()


def load_audio(path: Path, sample_rate_hz: int) -> np.ndarray:
    audio, _ = librosa.load(path, sr=sample_rate_hz, mono=True)
    return np.asarray(audio, dtype=np.float32)


def compute_rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def source_name_for(path: Path) -> str:
    stem = path.stem
    if "_" in stem:
        return stem.split("_", 1)[0]
    return "unknown"


def summarize_vector(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p10": None, "p50": None, "p90": None, "mean": None, "min": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "p10": float(np.percentile(array, 10)),
        "p50": float(np.percentile(array, 50)),
        "p90": float(np.percentile(array, 90)),
        "mean": float(np.mean(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def cumulative_energy_frequency(freqs: np.ndarray, psd: np.ndarray, quantile: float) -> float:
    cumulative = np.cumsum(psd, dtype=np.float64)
    total = float(cumulative[-1]) if cumulative.size else 0.0
    if total <= 0.0:
        return 0.0
    normalized = cumulative / total
    return float(np.interp(quantile, normalized, freqs))


def band_energy_ratio(freqs: np.ndarray, psd: np.ndarray, low_hz: float, high_hz: float) -> float:
    total = float(np.trapezoid(psd, freqs))
    if total <= 0.0:
        return 0.0
    mask = (freqs >= low_hz) & (freqs < high_hz)
    if not np.any(mask):
        return 0.0
    return float(np.trapezoid(psd[mask], freqs[mask]) / total)


def analyze_file(path: Path, sample_rate_hz: int) -> dict[str, float | str | int]:
    audio = load_audio(path, sample_rate_hz)
    freqs, psd = signal.welch(audio, fs=sample_rate_hz, nperseg=min(4096, max(len(audio), 256)))

    row: dict[str, float | str | int] = {
        "path": str(path.resolve()),
        "filename": path.name,
        "source": source_name_for(path),
        "sample_rate_hz": sample_rate_hz,
        "sample_count": int(audio.shape[0]),
        "duration_s": float(audio.shape[0] / sample_rate_hz),
        "rms": compute_rms(audio),
        "peak": float(np.max(np.abs(audio))) if audio.size else 0.0,
    }

    for quantile in ENERGY_QUANTILES:
        row[f"freq_q{int(round(quantile * 100)):02d}_hz"] = cumulative_energy_frequency(freqs, psd, quantile)

    for low_hz, high_hz in BANDS_HZ:
        row[f"band_{low_hz}_{high_hz}_ratio"] = band_energy_ratio(freqs, psd, low_hz, high_hz)

    row["above_3200_ratio"] = band_energy_ratio(freqs, psd, 3200, sample_rate_hz / 2.0)
    row["above_4000_ratio"] = band_energy_ratio(freqs, psd, 4000, sample_rate_hz / 2.0)
    row["above_5000_ratio"] = band_energy_ratio(freqs, psd, 5000, sample_rate_hz / 2.0)
    return row


def write_csv(path: Path, rows: list[dict[str, float | str | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_group_summary(rows: list[dict[str, float | str | int]]) -> dict[str, object]:
    numeric_keys = [
        key
        for key in rows[0].keys()
        if key not in {"path", "filename", "source", "sample_rate_hz", "sample_count"}
    ]
    summary: dict[str, object] = {
        "file_count": len(rows),
        "metrics": {},
    }
    for key in numeric_keys:
        values = [float(row[key]) for row in rows]
        summary["metrics"][key] = summarize_vector(values)
    return summary


def main() -> int:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    summary_json = Path(args.summary_json)
    per_file_csv = Path(args.per_file_csv)

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Missing input directory: {input_dir}")

    wav_paths = sorted(input_dir.glob("*.wav"))
    if args.limit is not None:
        wav_paths = wav_paths[: args.limit]
    if not wav_paths:
        raise FileNotFoundError(f"No WAV files found in {input_dir}")

    rows: list[dict[str, float | str | int]] = []
    for index, wav_path in enumerate(wav_paths, start=1):
        rows.append(analyze_file(wav_path, args.sample_rate))
        if args.verbose and (index == 1 or index % 250 == 0 or index == len(wav_paths)):
            print(f"processed {index}/{len(wav_paths)}")

    write_csv(per_file_csv, rows)

    source_groups: dict[str, list[dict[str, float | str | int]]] = defaultdict(list)
    for row in rows:
        source_groups[str(row["source"])].append(row)

    summary_payload = {
        "input_dir": str(input_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "file_count": len(rows),
        "sample_rate_hz": args.sample_rate,
        "global": build_group_summary(rows),
        "by_source": {
            source_name: build_group_summary(source_rows)
            for source_name, source_rows in sorted(source_groups.items())
        },
        "notes": {
            "freq_q01_hz": "Frequency below which 1% of cumulative spectral energy lies.",
            "freq_q95_hz": "Frequency below which 95% of cumulative spectral energy lies.",
            "freq_q99_hz": "Frequency below which 99% of cumulative spectral energy lies.",
            "above_3200_ratio": "Fraction of spectral energy above 3.2 kHz.",
            "above_4000_ratio": "Fraction of spectral energy above 4.0 kHz.",
            "above_5000_ratio": "Fraction of spectral energy above 5.0 kHz.",
        },
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(f"Processed {len(rows)} cry WAV files")
    print(f"Wrote {per_file_csv}")
    print(f"Wrote {summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
