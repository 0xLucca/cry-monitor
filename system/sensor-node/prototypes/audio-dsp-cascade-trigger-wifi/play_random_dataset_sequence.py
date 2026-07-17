#!/usr/bin/env python3
import argparse
import datetime as dt
import json
import pathlib
import random
import subprocess
import sys
import time
import wave

import evaluate_wavs


DEFAULT_DATASET_ROOT = pathlib.Path(
    "./ml/datasets/esp32_trigger_dataset_normalized"
)
DEFAULT_OUTPUT_PATH = (
    pathlib.Path(__file__).resolve().parent / "generated" / "playback-sequence.json"
)


def collect_files(dataset_root: pathlib.Path, label: str) -> list[pathlib.Path]:
    label_dir = dataset_root / label
    if label_dir.is_dir():
        files = sorted(label_dir.glob("*.wav"))
        if not files:
            raise ValueError(f"No WAV files found under {label_dir}")
        return files

    split_label_dirs = sorted(
        path for path in dataset_root.glob(f"*/{label}") if path.is_dir()
    )
    if not split_label_dirs:
        raise ValueError(
            f"Missing dataset label directory: {label_dir} and no split subdirectories were found"
        )

    files: list[pathlib.Path] = []
    for split_label_dir in split_label_dirs:
        files.extend(sorted(split_label_dir.glob("*.wav")))
    if not files:
        raise ValueError(
            f"No WAV files found under {label_dir} or split subdirectories for label {label}"
        )

    return files


def build_sequence(
    dataset_root: pathlib.Path,
    per_class: int,
    seed: int | None,
    order: str,
    labels: list[str],
) -> list[dict[str, object]]:
    rng = random.Random(seed)
    samples_by_label: dict[str, list[pathlib.Path]] = {}
    for label in labels:
        label_files = collect_files(dataset_root, label)
        if per_class > len(label_files):
            raise ValueError(
                f"Requested sample count exceeds available files for label {label}"
            )
        samples_by_label[label] = rng.sample(label_files, per_class)

    items: list[dict[str, object]] = []
    for label in labels:
        for path in samples_by_label[label]:
            items.append({"label": label, "path": path})

    if order == "alternate":
        if len(labels) != 2:
            raise ValueError("Alternate order requires exactly two labels")
        items = []
        first_label, second_label = labels
        for first_path, second_path in zip(
            samples_by_label[first_label], samples_by_label[second_label]
        ):
            items.append({"label": first_label, "path": first_path})
            items.append({"label": second_label, "path": second_path})
    elif order == "random":
        rng.shuffle(items)
    elif order == "blocks":
        pass
    else:
        raise ValueError(f"Unsupported order: {order}")

    sequence: list[dict[str, object]] = []
    for index, item in enumerate(items, start=1):
        path = pathlib.Path(item["path"])
        evaluation = evaluate_wavs.evaluate_file(path)
        best = evaluation["best_result"]
        with wave.open(str(path), "rb") as wav_file:
            duration_seconds = wav_file.getnframes() / wav_file.getframerate()
        sequence.append(
            {
                "index": index,
                "label": item["label"],
                "path": str(path),
                "duration_seconds": duration_seconds,
                "expected_pass": evaluation["passed"],
                "best_window_index": evaluation["best_window_index"],
                "best_score": best["score"],
                "f0_hz": best["f0_hz"],
                "acf_peak": best["acf_peak"],
                "spectral_centroid_hz": best["spectral_centroid_hz"],
                "harmonic_ratio": best["harmonic_ratio"],
                "cry_band_ratio": best["cry_band_ratio"],
                "energy_gate_passed": best["energy_gate_passed"],
                "zcr_gate_passed": best["zcr_gate_passed"],
                "periodicity_gate_passed": best["periodicity_gate_passed"],
                "spectral_gate_passed": best["spectral_gate_passed"],
            }
        )

    return sequence


def ensure_afplay() -> str:
    afplay = subprocess.run(
        ["which", "afplay"],
        check=False,
        capture_output=True,
        text=True,
    )
    path = afplay.stdout.strip()
    if afplay.returncode != 0 or not path:
        raise RuntimeError("afplay was not found. This helper currently supports macOS playback only.")
    return path


def print_item(item: dict[str, object], pause_seconds: float) -> None:
    gates = "".join(
        "1" if item[key] else "0"
        for key in (
            "energy_gate_passed",
            "zcr_gate_passed",
            "periodicity_gate_passed",
            "spectral_gate_passed",
        )
    )
    print(
        f"PLAY index={item['index']} label={item['label']} expected_pass={int(bool(item['expected_pass']))} "
        f"duration={float(item['duration_seconds']):.2f}s "
        f"best_score={float(item['best_score']):.4f} f0={float(item['f0_hz']):.1f}Hz "
        f"acf={float(item['acf_peak']):.4f} centroid={float(item['spectral_centroid_hz']):.1f}Hz "
        f"harmonic={float(item['harmonic_ratio']):.4f} cry_band={float(item['cry_band_ratio']):.4f} "
        f"gates={gates} file={item['path']}"
    )
    print(f"Pause after clip: {pause_seconds:.2f}s")


def play_item(afplay_path: str, item: dict[str, object], volume: float) -> None:
    subprocess.run(
        [afplay_path, "-v", f"{volume:.3f}", str(item["path"])],
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Play a random cry/non-cry sequence from the normalized dataset and print the expected DSP cascade verdict."
    )
    parser.add_argument(
        "--dataset-root",
        default=str(DEFAULT_DATASET_ROOT),
        help=(
            "Dataset root containing cry/ and non_cry/ folders directly, "
            "or split subdirectories such as train/cry and val/non_cry"
        ),
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=3,
        help="Number of random files to sample from each selected label",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible sampling",
    )
    parser.add_argument(
        "--order",
        choices=("alternate", "random", "blocks"),
        default="alternate",
        help="Playback order for cry and non-cry files",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        choices=("cry", "non_cry"),
        default=("cry", "non_cry"),
        help="Labels to sample and play",
    )
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=2.0,
        help="Silence gap between clips",
    )
    parser.add_argument(
        "--lead-in-seconds",
        type=float,
        default=3.0,
        help="Delay before the first clip so you can focus the ESP32 setup",
    )
    parser.add_argument(
        "--volume",
        type=float,
        default=1.0,
        help="afplay output volume multiplier",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the selected sequence without playing audio",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="JSON file for the sampled playback sequence",
    )
    args = parser.parse_args()

    dataset_root = pathlib.Path(args.dataset_root).expanduser().resolve()
    sequence = build_sequence(
        dataset_root=dataset_root,
        per_class=args.per_class,
        seed=args.seed,
        order=args.order,
        labels=list(args.labels),
    )

    output_path = pathlib.Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(sequence, indent=2), encoding="utf-8")
    print(f"Wrote playback manifest to {output_path}")

    for item in sequence:
        print_item(item, args.pause_seconds)

    if args.dry_run:
        return 0

    afplay_path = ensure_afplay()
    print(
        f"Starting playback in {args.lead_in_seconds:.2f}s. "
        "Watch the ESP32 serial monitor for Cascade pass / STATUS:TRIGGERED lines."
    )
    time.sleep(args.lead_in_seconds)

    for item in sequence:
        play_started_at = dt.datetime.now().strftime("%H:%M:%S")
        print(
            f"START index={item['index']} label={item['label']} time={play_started_at} "
            f"duration={float(item['duration_seconds']):.2f}s file={item['path']}",
            flush=True,
        )
        play_item(afplay_path, item, args.volume)
        time.sleep(args.pause_seconds)

    print("Playback sequence complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
