#!/usr/bin/env python3
"""Build and integrity-check the two Google Drive upload archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from validate_yamnet_e1_dataset import validate


CODE_PATHS = [
    Path("requirements-colab.txt"),
    Path("precompute_yamnet_embeddings.py"),
    Path("train_yamnet_multitask.py"),
    Path("validate_yamnet_e1_dataset.py"),
    Path("configs/yamnet_e1_primary.json"),
    Path("configs/yamnet_e1_dbl_research_ablation.json"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def add_file(archive: zipfile.ZipFile, source: Path, destination: str) -> None:
    info = zipfile.ZipInfo(destination, date_time=(2026, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    with source.open("rb") as input_handle, archive.open(info, "w") as output_handle:
        shutil.copyfileobj(input_handle, output_handle, length=1024 * 1024)


def create_code_archive(model_root: Path, output_path: Path) -> int:
    count = 0
    with zipfile.ZipFile(
        output_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for relative in CODE_PATHS:
            source = model_root / relative
            if not source.is_file():
                raise FileNotFoundError(source)
            destination = relative.as_posix()
            if destination.startswith("colab/"):
                destination = Path(destination).name
            add_file(archive, source, destination)
            count += 1
    return count


def create_data_archive(dataset_root: Path, output_path: Path) -> int:
    count = 0
    prefix = dataset_root.name
    with zipfile.ZipFile(
        output_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for source in sorted(dataset_root.rglob("*")):
            if not source.is_file():
                continue
            relative = source.relative_to(dataset_root).as_posix()
            add_file(archive, source, f"{prefix}/{relative}")
            count += 1
    return count


def main() -> None:
    model_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=model_root / "generated" / "yamnet_e1_prepared_v1",
    )
    parser.add_argument(
        "--output-root", type=Path, default=model_root / "uploads"
    )
    args = parser.parse_args()
    validation = validate(args.dataset_root, verify_all_hashes=True)
    if not validation["valid"]:
        raise ValueError(f"Dataset validation failed: {validation['errors']}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    code_zip = args.output_root / "yamnet_e1_colab_code.zip"
    data_zip = args.output_root / "yamnet_e1_prepared_v1.zip"
    code_files = create_code_archive(model_root, code_zip)
    data_files = create_data_archive(args.dataset_root, data_zip)

    for path in (code_zip, data_zip):
        with zipfile.ZipFile(path) as archive:
            corrupt = archive.testzip()
        if corrupt:
            raise ValueError(f"Archive integrity failure in {path}: {corrupt}")

    result = {
        "dataset_validation": validation,
        "archives": {
            code_zip.name: {
                "files": code_files,
                "bytes": code_zip.stat().st_size,
                "sha256": sha256(code_zip),
            },
            data_zip.name: {
                "files": data_files,
                "bytes": data_zip.stat().st_size,
                "sha256": sha256(data_zip),
            },
        },
    }
    (args.output_root / "upload_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    checksum_lines = [
        f"{details['sha256']}  {name}"
        for name, details in sorted(result["archives"].items())
    ]
    (args.output_root / "SHA256SUMS").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
