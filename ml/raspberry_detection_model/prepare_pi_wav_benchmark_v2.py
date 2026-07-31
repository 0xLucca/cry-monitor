#!/usr/bin/env python3
"""Build a deterministic hard-negative Raspberry Pi benchmark for model v2."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parent
BENCHMARK_NAME = "pi_wav_benchmark_v2"
SELECTION = {
    (1, "donateacry_original", ""): 20,
    (1, "donateacry_rerecorded", ""): 20,
    (1, "icsd_strong_cry", ""): 20,
    (0, "desed", "domestic_sound"): 15,
    (0, "desed", "domestic_speech"): 15,
    (0, "esc50", "environmental_sound"): 10,
    (0, "icsd_cry_background", "cry_recording_background"): 20,
    (0, "icsd_strong_snoring", "snoring"): 20,
    (0, "speech_commands_v2", "adult_speech"): 20,
    (0, "target_mic_rerecorded_noncry", "target_microphone_noncry"): 20,
    (0, "urbansound8k", "urban_environment"): 20,
    (0, "vocalsound", "human_vocalization:cough"): 10,
    (0, "vocalsound", "human_vocalization:laughter"): 10,
    (0, "vocalsound", "human_vocalization:sigh"): 10,
    (0, "vocalsound", "human_vocalization:sneeze"): 10,
    (0, "vocalsound", "human_vocalization:sniff"): 10,
    (0, "vocalsound", "human_vocalization:throatclearing"): 10,
}
FIELDS = [
    "file",
    "label",
    "source_name",
    "negative_subtype",
    "example_id",
    "bag_id",
    "group_id",
    "source_relpath",
    "prepared_sha256",
    "annotation_type",
    "valid_start_s",
    "valid_duration_s",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_rank(row: dict[str, str]) -> str:
    value = f"{row['bag_id']}|{row['example_id']}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=MODEL_ROOT / "generated" / "raspberry_binary_v2",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=MODEL_ROOT / "generated" / BENCHMARK_NAME,
    )
    parser.add_argument(
        "--archive-root",
        type=Path,
        default=MODEL_ROOT / "uploads",
    )
    args = parser.parse_args()

    with (args.dataset_root / "manifest.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        records = list(csv.DictReader(handle))

    selected: list[dict[str, str]] = []
    for (label, source, negative_subtype), count in SELECTION.items():
        candidates = [
            row
            for row in records
            if row["split"] == "test"
            and int(row["label"]) == label
            and row["source_name"] == source
            and (
                not negative_subtype
                or row["negative_subtype"] == negative_subtype
            )
            and (row["annotation_type"] != "weak_bag" or row["view_index"] == "0")
        ]
        candidates.sort(key=stable_rank)
        if len(candidates) < count:
            key = f"label={label}:source={source}:subtype={negative_subtype or 'cry'}"
            raise RuntimeError(f"Only {len(candidates)} candidates for {key}")
        selected.extend(candidates[:count])

    selected.sort(
        key=lambda row: (
            int(row["label"]),
            row["source_name"],
            row["negative_subtype"],
            stable_rank(row),
        )
    )
    audio_root = args.output_root / "audio"
    audio_root.mkdir(parents=True, exist_ok=True)
    output: list[dict[str, str]] = []
    expected_files: set[str] = set()
    for index, row in enumerate(selected):
        safe_source = row["source_name"].replace("/", "_")
        name = f"{index:03d}_label{row['label']}_{safe_source}_{row['example_id']}.wav"
        source = args.dataset_root / row["audio_path"]
        destination = audio_root / name
        shutil.copy2(source, destination)
        if sha256(destination) != row["prepared_sha256"]:
            raise RuntimeError(f"Copied WAV digest mismatch: {destination}")
        expected_files.add(name)
        output.append({field: row.get(field, "") for field in FIELDS if field != "file"})
        output[-1]["file"] = name

    actual_files = {path.name for path in audio_root.glob("*.wav")}
    extra = actual_files - expected_files
    if extra:
        raise RuntimeError(f"Benchmark output contains {len(extra)} stale WAV files")
    with (args.output_root / "manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(output)

    summary = {
        "benchmark": BENCHMARK_NAME,
        "files": len(output),
        "counts": dict(
            sorted(
                Counter(
                    f"label={row['label']}:source={row['source_name']}:subtype={row['negative_subtype'] or 'cry'}"
                    for row in output
                ).items()
            )
        ),
    }
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    args.archive_root.mkdir(parents=True, exist_ok=True)
    archive_path = args.archive_root / f"{BENCHMARK_NAME}.zip"
    files = sorted(path for path in args.output_root.rglob("*") if path.is_file())
    with zipfile.ZipFile(
        archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for path in files:
            archive.write(
                path,
                (Path(BENCHMARK_NAME) / path.relative_to(args.output_root)).as_posix(),
            )
    result = {
        **summary,
        "archive": str(archive_path.resolve()),
        "archive_bytes": archive_path.stat().st_size,
        "archive_sha256": sha256(archive_path),
    }
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
