#!/usr/bin/env python3
"""Split the Raspberry EfficientAT models into one shared prefix and two tails."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import onnx
from onnx import ModelProto, TensorProto, numpy_helper, utils

MODEL_ROOT = Path(__file__).resolve().parent
REPO_ROOT = MODEL_ROOT.parent.parent
DEFAULT_DETECTOR = (
    MODEL_ROOT
    / "artifacts"
    / "efficientat_mn10_binary_v2"
    / "efficientat_mn10_cry_instance.onnx"
)
DEFAULT_TYPE_MODEL = (
    REPO_ROOT
    / "ml"
    / "raspberry_classification_model"
    / "artifacts"
    / "efficientat_mn10_type_dbl_tier12_v3"
    / "efficientat_mn10_cry_type_dbl_tier12_v3_instance.onnx"
)
DEFAULT_OUTPUT_DIR = MODEL_ROOT / "artifacts" / "efficientat_mn10_shared_prefix_v1"
CUT_VALUE = "/backbone/features.11/block/block.3/block.3.0/Conv_output_0"
SHARED_INPUT = "mel_spectrogram"
SHARED_OUTPUT = "shared_embedding"
DETECTOR_OUTPUT = "cry_probability"
TYPE_OUTPUT = "type_logits"
PREFIX_NAME = "efficientat_mn10_shared_prefix.onnx"
BINARY_TAIL_NAME = "efficientat_mn10_cry_binary_tail.onnx"
TYPE_TAIL_NAME = "efficientat_mn10_cry_type_tail.onnx"
MANIFEST_NAME = "shared_pipeline_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_signature(tensor: TensorProto) -> tuple[Any, ...]:
    array = numpy_helper.to_array(tensor)
    return (
        tuple(array.shape),
        array.dtype.str,
        hashlib.sha256(array.tobytes()).hexdigest(),
    )


def value_sources(model: ModelProto) -> dict[str, tuple[Any, ...]]:
    sources: dict[str, tuple[Any, ...]] = {
        value.name: ("input", index) for index, value in enumerate(model.graph.input)
    }
    sources.update(
        {
            value.name: ("initializer", *tensor_signature(value))
            for value in model.graph.initializer
        }
    )
    for node_index, node in enumerate(model.graph.node):
        for output_index, output in enumerate(node.output):
            sources[output] = ("node", node_index, output_index)
    return sources


def producer_index(model: ModelProto, value_name: str) -> int:
    for index, node in enumerate(model.graph.node):
        if value_name in node.output:
            return index
    raise ValueError(f"Could not find producer for {value_name}")


def validate_common_prefix(
    detector: ModelProto,
    type_model: ModelProto,
    cut_value: str,
) -> int:
    detector_cut = producer_index(detector, cut_value)
    type_cut = producer_index(type_model, cut_value)
    if detector_cut != type_cut:
        raise RuntimeError(
            f"Cut producer differs: detector node {detector_cut}, type node {type_cut}"
        )

    detector_sources = value_sources(detector)
    type_sources = value_sources(type_model)
    for index in range(detector_cut + 1):
        detector_node = detector.graph.node[index]
        type_node = type_model.graph.node[index]
        if (
            detector_node.op_type != type_node.op_type
            or detector_node.domain != type_node.domain
            or len(detector_node.input) != len(type_node.input)
            or len(detector_node.output) != len(type_node.output)
        ):
            raise RuntimeError(f"Prefix topology diverges at node {index}")
        detector_attributes = [
            value.SerializeToString() for value in detector_node.attribute
        ]
        type_attributes = [value.SerializeToString() for value in type_node.attribute]
        if detector_attributes != type_attributes:
            raise RuntimeError(f"Prefix attributes diverge at node {index}")
        for input_index, (detector_input, type_input) in enumerate(
            zip(detector_node.input, type_node.input, strict=True)
        ):
            if detector_input == type_input == "":
                continue
            if detector_sources.get(detector_input) != type_sources.get(type_input):
                raise RuntimeError(
                    f"Prefix input diverges at node {index}, input {input_index}: "
                    f"{detector_input} != {type_input}"
                )
    return detector_cut


def rename_value(model: ModelProto, old_name: str, new_name: str) -> None:
    for value in (
        list(model.graph.input)
        + list(model.graph.output)
        + list(model.graph.value_info)
    ):
        if value.name == old_name:
            value.name = new_name
    for node in model.graph.node:
        for index, value in enumerate(node.input):
            if value == old_name:
                node.input[index] = new_name
        for index, value in enumerate(node.output):
            if value == old_name:
                node.output[index] = new_name


def rewrite_type_batch_shape(model: ModelProto, cut_value: str) -> None:
    changed = 0
    for node in model.graph.node:
        if node.op_type == "Shape" and list(node.input) == [SHARED_INPUT]:
            node.input[0] = cut_value
            changed += 1
    if changed != 1:
        raise RuntimeError(f"Expected one type-output Shape rewrite, found {changed}")


def add_metadata(model: ModelProto, role: str, source_sha256: str) -> None:
    model.doc_string = "EfficientAT MN10 shared-prefix Raspberry inference pipeline"
    metadata = {
        "cry_monitor.pipeline_role": role,
        "cry_monitor.cut_value": CUT_VALUE,
        "cry_monitor.source_sha256": source_sha256,
    }
    del model.metadata_props[:]
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value


def finalize_model(
    path: Path,
    *,
    role: str,
    source_sha256: str,
    rename_cut: bool,
) -> None:
    model = onnx.load(path)
    if rename_cut:
        rename_value(model, CUT_VALUE, SHARED_OUTPUT)
    add_metadata(model, role, source_sha256)
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


def build_pipeline(
    detector_path: Path, type_path: Path, output_dir: Path
) -> dict[str, Any]:
    if not detector_path.is_file():
        raise FileNotFoundError(detector_path)
    if not type_path.is_file():
        raise FileNotFoundError(type_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    detector_sha256 = sha256(detector_path)
    type_sha256 = sha256(type_path)
    detector = onnx.shape_inference.infer_shapes(onnx.load(detector_path))
    type_model = onnx.shape_inference.infer_shapes(onnx.load(type_path))
    cut_node_index = validate_common_prefix(detector, type_model, CUT_VALUE)
    rewrite_type_batch_shape(type_model, CUT_VALUE)
    type_model = onnx.shape_inference.infer_shapes(type_model)

    with tempfile.TemporaryDirectory(prefix="cry-shared-onnx-") as temporary_name:
        temporary = Path(temporary_name)
        detector_inferred = temporary / "detector.onnx"
        type_inferred = temporary / "type.onnx"
        onnx.save(detector, detector_inferred)
        onnx.save(type_model, type_inferred)

        generated = {
            "shared_prefix": temporary / PREFIX_NAME,
            "binary_tail": temporary / BINARY_TAIL_NAME,
            "type_tail": temporary / TYPE_TAIL_NAME,
        }
        utils.extract_model(
            str(detector_inferred),
            str(generated["shared_prefix"]),
            [SHARED_INPUT],
            [CUT_VALUE],
        )
        utils.extract_model(
            str(detector_inferred),
            str(generated["binary_tail"]),
            [CUT_VALUE],
            [DETECTOR_OUTPUT],
        )
        utils.extract_model(
            str(type_inferred),
            str(generated["type_tail"]),
            [CUT_VALUE],
            [TYPE_OUTPUT],
        )

        finalize_model(
            generated["shared_prefix"],
            role="shared_prefix",
            source_sha256=detector_sha256,
            rename_cut=True,
        )
        finalize_model(
            generated["binary_tail"],
            role="binary_tail",
            source_sha256=detector_sha256,
            rename_cut=True,
        )
        finalize_model(
            generated["type_tail"],
            role="type_tail",
            source_sha256=type_sha256,
            rename_cut=True,
        )

        output_paths: dict[str, Path] = {}
        for role, temporary_path in generated.items():
            target = output_dir / temporary_path.name
            temporary_path.replace(target)
            output_paths[role] = target

    manifest = {
        "format_version": 1,
        "architecture": "efficientat_mn10_shared_prefix_two_conditional_tails",
        "cut": {
            "source_value": CUT_VALUE,
            "runtime_value": SHARED_OUTPUT,
            "producer_node_index": cut_node_index,
            "shape": ["batch", 112, 8, 13],
            "dtype": "float32",
        },
        "sources": {
            "detector": {
                "path": str(detector_path.resolve()),
                "sha256": detector_sha256,
            },
            "type_classifier": {
                "path": str(type_path.resolve()),
                "sha256": type_sha256,
            },
        },
        "artifacts": {
            role: {
                "filename": path.name,
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for role, path in output_paths.items()
        },
    }
    manifest_path = output_dir / MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
    parser.add_argument("--type-model", type=Path, default=DEFAULT_TYPE_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_pipeline(
        args.detector.resolve(),
        args.type_model.resolve(),
        args.output_dir.resolve(),
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
