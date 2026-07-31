#!/usr/bin/env python3
"""Build reproducible dataset and code ZIP files for the Colab notebook."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parent
DATASET_NAME = "raspberry_binary_v2"
CODE_ARCHIVE_NAME = "raspberry_detector_code_v2.zip"
DATASET_ARCHIVE_NAME = f"{DATASET_NAME}.zip"
CODE_FILES = [
    Path("requirements-colab.txt"),
    Path("download_hard_negative_sources.py"),
    Path("prepare_binary_dataset_v2.py"),
    Path("validate_binary_dataset.py"),
    Path("build_colab_uploads_v2.py"),
    Path("train_efficientat_detector.py"),
    Path("configs/efficientat_mn10_binary_v2.json"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def add_file(
    archive: zipfile.ZipFile,
    source: Path,
    destination: str,
) -> None:
    archive.write(source, destination)


def build_code_archive(output: Path) -> int:
    files = [MODEL_ROOT / relative for relative in CODE_FILES]
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Code archive inputs are missing: {missing}")
    with zipfile.ZipFile(
        output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for source, relative in zip(files, CODE_FILES):
            add_file(
                archive,
                source,
                (Path("raspberry_detector_code_v2") / relative).as_posix(),
            )
    return len(files)


def build_dataset_archive(dataset_root: Path, output: Path) -> int:
    manifest = dataset_root / "manifest.csv"
    checksums = dataset_root / "checksums.sha256"
    if not manifest.is_file() or not checksums.is_file():
        raise FileNotFoundError(
            "The prepared dataset is incomplete. "
            "Run prepare_binary_dataset_v2.py first."
        )
    files = sorted(path for path in dataset_root.rglob("*") if path.is_file())
    with zipfile.ZipFile(
        output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for index, source in enumerate(files, start=1):
            relative = source.relative_to(dataset_root)
            add_file(
                archive,
                source,
                (Path(DATASET_NAME) / relative).as_posix(),
            )
            if index % 500 == 0 or index == len(files):
                print(f"Packed dataset files: {index}/{len(files)}", flush=True)
    return len(files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=MODEL_ROOT / "generated" / DATASET_NAME,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=MODEL_ROOT / "uploads",
    )
    parser.add_argument(
        "--skip-dataset",
        action="store_true",
        help="Rebuild only the small code archive.",
    )
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    code_path = args.output_root / CODE_ARCHIVE_NAME
    code_count = build_code_archive(code_path)
    results: dict[str, object] = {
        "code_archive": str(code_path.resolve()),
        "code_files": code_count,
        "code_bytes": code_path.stat().st_size,
        "code_sha256": sha256(code_path),
    }
    dataset_path = args.output_root / DATASET_ARCHIVE_NAME
    if args.skip_dataset:
        if not dataset_path.is_file():
            raise FileNotFoundError(
                f"{dataset_path} does not exist; remove --skip-dataset"
            )
        with zipfile.ZipFile(dataset_path) as archive:
            dataset_count = len(archive.infolist())
    else:
        dataset_count = build_dataset_archive(args.dataset_root, dataset_path)
    results.update(
        {
            "dataset_archive": str(dataset_path.resolve()),
            "dataset_files": dataset_count,
            "dataset_bytes": dataset_path.stat().st_size,
            "dataset_sha256": sha256(dataset_path),
        }
    )
    (args.output_root / "upload_manifest_v2.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(results, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
