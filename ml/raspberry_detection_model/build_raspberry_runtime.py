#!/usr/bin/env python3
"""Package the Raspberry Pi receiver, deployment models, and runtime configuration."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parent
MODEL_NAME = "efficientat_mn10_cry_instance.onnx"


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def detector_config(root: Path, model: Path) -> dict:
    config_path = root / "runtime_config.json"
    model_digest = digest(model)
    if config_path.is_file():
        config = json.loads(config_path.read_text())
        if model_digest != config["model_sha256"]:
            raise ValueError("Detector weights do not match the runtime configuration")
        return config

    evaluation = json.loads((root / "evaluation.json").read_text())
    with (root / "operating_points.csv").open(newline="") as handle:
        thresholds = {
            round(float(row["target_validation_recall"]), 2): float(row["threshold"])
            for row in csv.DictReader(handle)
        }
    return {
        "model_file": MODEL_NAME,
        "model_sha256": model_digest,
        "thresholds": {
            "conservative": 0.5,
            "balanced": float(evaluation["primary_operating_point"]["threshold"]),
            "high_sensitivity": thresholds[0.97],
            "maximum_sensitivity": thresholds[0.98],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=MODEL_ROOT / "artifacts" / "efficientat_mn10_binary_v2")
    parser.add_argument("--output-root", type=Path, default=MODEL_ROOT / "uploads")
    parser.add_argument("--package-name", help="Name of the ZIP archive and its top-level directory.")
    args = parser.parse_args()
    version = args.artifact_root.name.rsplit("_", maxsplit=1)[-1]
    name = args.package_name or f"raspberry_cry_pipeline_runtime_{version}"
    model = args.artifact_root / MODEL_NAME
    config = detector_config(args.artifact_root, model)
    files = {MODEL_NAME: model}
    for path in sorted((MODEL_ROOT / "raspberry_pi").glob("*.py")):
        files[path.name] = path
    files["requirements.txt"] = MODEL_ROOT / "raspberry_pi" / "requirements.txt"
    args.output_root.mkdir(exist_ok=True, parents=True)
    archive_path = args.output_root / f"{name}.zip"
    with tempfile.TemporaryDirectory(dir=args.output_root) as temporary:
        staging = Path(temporary)
        with zipfile.ZipFile(staging / "runtime.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for filename, path in files.items():
                archive.write(path, f"{name}/{filename}")
            archive.writestr(f"{name}/runtime_config.json", json.dumps(config, indent=2) + "\n")
        (staging / "runtime.zip").replace(archive_path)
    manifest = {
        "archive": str(archive_path.resolve()),
        "bytes": archive_path.stat().st_size,
        "sha256": digest(archive_path),
        "model_sha256": config["model_sha256"],
    }
    (args.output_root / f"raspberry_runtime_upload_{version}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(archive_path)


if __name__ == "__main__":
    main()
