import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_ROOT = REPO_ROOT / "ml" / "datasets"
DEFAULT_OUTPUT_ROOT = DEFAULT_SOURCE_ROOT / "esp32_trigger_dataset_normalized"
DEFAULT_SUMMARY_PATH = DEFAULT_OUTPUT_ROOT / "prepare_summary.json"

SOURCE_SPECS = {
    "donateacry": {
        "source_dir": Path("donateacry-corpus"),
        "glob": "*.wav",
        "label": "cry",
    },
    "icsd_infantcry": {
        "source_dir": Path("ICSD") / "data" / "audio",
        "glob": "*.wav",
        "label": "cry",
        "filename_substring": "infantcry",
    },
    "esc50": {
        "source_dir": Path("ESC-50"),
        "glob": "*.wav",
        "label": "non_cry",
    },
    "urbansound8k": {
        "source_dir": Path("UrbanSound8K"),
        "glob": "*.wav",
        "label": "non_cry",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        "Normalize the ESP32 trigger dataset into flat cry/non_cry folders"
    )
    parser.add_argument(
        "--source-root",
        default=str(DEFAULT_SOURCE_ROOT),
        help="Root directory containing the raw top-level source folders.",
    )
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Output root directory where cry/ and non_cry/ will be created.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Target sample rate for normalized WAV files.",
    )
    parser.add_argument(
        "--summary-path",
        default=str(DEFAULT_SUMMARY_PATH),
        help="Output JSON summary path.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete the output root before processing.",
    )
    parser.add_argument(
        "--limit-per-source",
        type=int,
        default=None,
        help="Optional cap on WAV files per source, useful for debugging.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print every processed or skipped file.",
    )
    return parser.parse_args()


def sanitize_name(value):
    value = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return value or "sample"


def build_output_name(source_name, relative_path):
    stem = sanitize_name(relative_path.with_suffix("").as_posix())
    digest = hashlib.md5(relative_path.as_posix().encode("utf-8")).hexdigest()[:10]
    return f"{source_name}_{stem}_{digest}.wav"


def normalize_waveform(audio):
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.0:
        audio = audio / peak
        audio = np.clip(audio * 0.99, -0.99, 0.99)
    return audio.astype(np.float32, copy=False)


def normalize_wav(input_path, output_path, sample_rate):
    audio, _ = librosa.load(input_path, sr=sample_rate, mono=True)
    audio = normalize_waveform(audio)
    sf.write(output_path, audio, sample_rate, subtype="PCM_16")


def resolve_source_dir(source_root, relative_dir):
    source_dir = source_root / relative_dir
    if not source_dir.exists():
        raise FileNotFoundError(f"Missing expected dataset folder: {source_dir}")
    return source_dir


def collect_wavs(source_dir, filename_substring=None):
    wav_paths = sorted(source_dir.rglob("*.wav"))
    if filename_substring:
        needle = filename_substring.lower()
        wav_paths = [path for path in wav_paths if needle in path.name.lower()]
    return wav_paths


def build_empty_summary(args, source_root, output_root):
    return {
        "source_root": str(source_root.resolve()),
        "output_root": str(output_root.resolve()),
        "sample_rate": args.sample_rate,
        "sources": {},
        "labels": {"cry": 0, "non_cry": 0},
        "processed_total": 0,
        "skipped_total": 0,
        "errors": [],
    }


def write_summary(summary_path, summary):
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    args = parse_args()
    source_root = Path(args.source_root)
    output_root = Path(args.output_root)
    summary_path = Path(args.summary_path)

    if not source_root.exists():
        raise FileNotFoundError(f"Missing source root: {source_root}")

    if args.clean and output_root.exists():
        shutil.rmtree(output_root)

    output_root.mkdir(parents=True, exist_ok=True)
    for label in ("cry", "non_cry"):
        (output_root / label).mkdir(parents=True, exist_ok=True)

    summary = build_empty_summary(args, source_root, output_root)

    for source_name, spec in SOURCE_SPECS.items():
        source_dir = resolve_source_dir(source_root, spec["source_dir"])
        wav_paths = collect_wavs(
            source_dir,
            filename_substring=spec.get("filename_substring"),
        )
        discovered_count = len(wav_paths)
        if args.limit_per_source is not None:
            wav_paths = wav_paths[: args.limit_per_source]

        print(
            f"Processing {source_name}: {len(wav_paths)} WAV files"
            f" (discovered {discovered_count})"
        )
        source_summary = {
            "source_dir": str(source_dir.resolve()),
            "label": spec["label"],
            "discovered": discovered_count,
            "attempted": len(wav_paths),
            "processed": 0,
            "skipped": 0,
        }

        for index, wav_path in enumerate(wav_paths, start=1):
            relative_path = wav_path.relative_to(source_dir)
            output_name = build_output_name(source_name, relative_path)
            output_path = output_root / spec["label"] / output_name

            try:
                normalize_wav(wav_path, output_path, args.sample_rate)
            except Exception as exc:
                source_summary["skipped"] += 1
                summary["skipped_total"] += 1
                summary["errors"].append(
                    {
                        "source": source_name,
                        "input": str(wav_path.resolve()),
                        "error": str(exc),
                    }
                )
                if args.verbose:
                    print(f"  skipped {wav_path}: {exc}")
                continue

            source_summary["processed"] += 1
            summary["labels"][spec["label"]] += 1
            summary["processed_total"] += 1

            if args.verbose:
                print(f"  wrote {output_path}")

            if index % 250 == 0:
                print(f"  {source_name}: processed {index}/{len(wav_paths)}")

        summary["sources"][source_name] = source_summary

    write_summary(summary_path, summary)
    print("Done.")
    print(f"Output root: {output_root.resolve()}")
    print(f"Summary JSON: {summary_path.resolve()}")
    print(f"Cry files: {summary['labels']['cry']}")
    print(f"Non-cry files: {summary['labels']['non_cry']}")
    print(f"Skipped files: {summary['skipped_total']}")


if __name__ == "__main__":
    main()
