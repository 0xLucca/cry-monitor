#!/usr/bin/env python3
"""Build a deterministic multi-source WAV benchmark for Raspberry Pi timing."""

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
BENCHMARK_NAME = "pi_wav_benchmark_v1"
SELECTION = {
    (1, "original"): 20,
    (1, "target_mic_rerecorded"): 20,
    (0, "esc50"): 8,
    (0, "icsd_cry_background"): 8,
    (0, "icsd_strong_snoring"): 8,
    (0, "target_mic_rerecorded_noncry"): 8,
    (0, "urbansound8k"): 8,
}
FIELDS = [
    "file",
    "label",
    "source_name",
    "example_id",
    "bag_id",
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=MODEL_ROOT / "generated" / "raspberry_binary_v1",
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
    for (label, source), count in SELECTION.items():
        candidates = [
            row
            for row in records
            if row["split"] == "test"
            and int(row["label"]) == label
            and row["source_name"] == source
            and (row["annotation_type"] != "weak_bag" or row["view_index"] == "0")
        ]
        candidates.sort(key=lambda row: (row["bag_id"], row["example_id"]))
        if len(candidates) < count:
            raise RuntimeError(
                f"Only {len(candidates)} candidates for {label}:{source}"
            )
        selected.extend(candidates[:count])

    selected.sort(
        key=lambda row: (
            int(row["label"]),
            row["source_name"],
            row["bag_id"],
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
        output.append(
            {
                "file": name,
                "label": row["label"],
                "source_name": row["source_name"],
                "example_id": row["example_id"],
                "bag_id": row["bag_id"],
                "source_relpath": row["source_relpath"],
                "prepared_sha256": row["prepared_sha256"],
                "annotation_type": row["annotation_type"],
                "valid_start_s": row["valid_start_s"],
                "valid_duration_s": row["valid_duration_s"],
            }
        )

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
                    f"label={row['label']}:source={row['source_name']}"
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
