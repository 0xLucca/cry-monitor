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
CLASSIFICATION_ROOT = MODEL_ROOT.parent / "raspberry_classification_model"
TYPE_NAME = "efficientat_mn10_cry_type_instance.onnx"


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
    parser.add_argument("--type-artifact-root", type=Path, default=CLASSIFICATION_ROOT / "artifacts" / "efficientat_mn10_type_dbl_tier12_v3")
    parser.add_argument("--type-abstention-threshold", type=float, default=0.70)
    args = parser.parse_args()
    version = args.artifact_root.name.rsplit("_", maxsplit=1)[-1]
    name = args.package_name or f"raspberry_cry_pipeline_runtime_{version}"
    model = args.artifact_root / MODEL_NAME
    config = detector_config(args.artifact_root, model)
    files = {MODEL_NAME: model}
    for path in sorted((MODEL_ROOT / "raspberry_pi").glob("*.py")):
        files[path.name] = path
    files["requirements.txt"] = MODEL_ROOT / "raspberry_pi" / "requirements.txt"
    candidates = sorted(args.type_artifact_root.glob("*_instance.onnx"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one classifier model in {args.type_artifact_root}")
    type_model = candidates[0]
    label_map = json.loads((args.type_artifact_root / "label_map.json").read_text())
    threshold = args.type_abstention_threshold
    if threshold is None:
        threshold = float(label_map["abstention_threshold"])
    if not 0.0 <= threshold <= 1.0:
        parser.error("--type-abstention-threshold must be between zero and one")
    label_map["abstention_threshold"] = threshold
    config.update(
        type_model_file=TYPE_NAME,
        type_model_sha256=digest(type_model),
        type_abstention_threshold=threshold,
    )
    files[TYPE_NAME] = type_model
    files["run_cry_type_classifier.py"] = CLASSIFICATION_ROOT / "raspberry_pi" / "run_cry_type_classifier.py"
    args.output_root.mkdir(exist_ok=True, parents=True)
    archive_path = args.output_root / f"{name}.zip"
    with tempfile.TemporaryDirectory(dir=args.output_root) as temporary:
        staging = Path(temporary)
        from build_shared_onnx_pipeline import build_pipeline

        graphs = build_pipeline(model, type_model, staging)["artifacts"]
        for key, graph in graphs.items():
            filename = graph["filename"]
            files[filename] = staging / filename
            config[f"{key}_sha256"] = digest(files[filename])
        with zipfile.ZipFile(staging / "runtime.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for filename, path in files.items():
                archive.write(path, f"{name}/{filename}")
            archive.writestr(f"{name}/runtime_config.json", json.dumps(config, indent=2) + "\n")
            archive.writestr(f"{name}/cry_type_label_map.json", json.dumps(label_map, indent=2) + "\n")
        (staging / "runtime.zip").replace(archive_path)
    manifest = {
        "archive": str(archive_path.resolve()),
        "bytes": archive_path.stat().st_size,
        "sha256": digest(archive_path),
        "model_sha256": config["model_sha256"],
    }
    manifest["type_model_sha256"] = config["type_model_sha256"]
    (args.output_root / f"raspberry_runtime_upload_{version}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(archive_path)


if __name__ == "__main__":
    main()
