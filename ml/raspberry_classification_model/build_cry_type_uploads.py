#!/usr/bin/env python3
"""Build verified Colab upload archives for the cry-type classifier."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
CODE_FILES = [
    Path("train_efficientat_type_classifier.py"),
    Path("validate_cry_type_dataset.py"),
    Path("requirements-efficientat-colab.txt"),
    Path("configs/efficientat_mn10_type_v1.json"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def add_file(archive: zipfile.ZipFile, source: Path, target: Path) -> None:
    archive.write(source, target.as_posix())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT / "generated" / "cry_type_merged_v1",
    )
    parser.add_argument("--output-root", type=Path, default=PROJECT / "uploads")
    args = parser.parse_args()
    missing = [str(PROJECT / path) for path in CODE_FILES if not (PROJECT / path).is_file()]
    if not args.dataset_root.is_dir():
        missing.append(str(args.dataset_root))
    if missing:
        raise FileNotFoundError(f"Missing upload inputs: {missing}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    code_zip = args.output_root / "cry_type_classifier_code_v1.zip"
    data_zip = args.output_root / "cry_type_merged_v1.zip"

    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for relative in CODE_FILES:
            add_file(archive, PROJECT / relative, Path("cry_type_classifier_code_v1") / relative)

    files = sorted(path for path in args.dataset_root.rglob("*") if path.is_file())
    with zipfile.ZipFile(data_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for index, path in enumerate(files, start=1):
            add_file(
                archive,
                path,
                Path("cry_type_merged_v1") / path.relative_to(args.dataset_root),
            )
            if index % 500 == 0 or index == len(files):
                print(f"Archived dataset files: {index}/{len(files)}", flush=True)

    result = {
        "schema_version": 1,
        "code_archive": code_zip.name,
        "code_bytes": code_zip.stat().st_size,
        "code_sha256": sha256(code_zip),
        "dataset_archive": data_zip.name,
        "dataset_bytes": data_zip.stat().st_size,
        "dataset_sha256": sha256(data_zip),
    }
    manifest = args.output_root / "cry_type_upload_manifest_v1.json"
    manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (args.output_root / "CRY_TYPE_SHA256SUMS").write_text(
        f"{result['code_sha256']}  {code_zip.name}\n"
        f"{result['dataset_sha256']}  {data_zip.name}\n"
    )
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
