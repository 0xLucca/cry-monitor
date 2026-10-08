#!/usr/bin/env python3
"""Run the informational EfficientAT cry-type classifier on confirmed cries.

The binary detector remains authoritative. This module only estimates a likely
cry type after a clip has passed the cry / non-cry stage, and it returns
``unknown`` when the calibrated confidence is below the deployment's
abstention threshold (or the saved artifact threshold for offline evaluation).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from run_cry_detector import (
    INSTANCE_SECONDS,
    N_MELS,
    EncodedEfficientATInput,
    PreparedEfficientATInput,
    efficientat_spectrogram,
    load_wav,
    prepare_efficientat_input,
    temporal_instances,
    validate_encoded_input,
)

LABELS = ["belly_pain", "burping", "discomfort", "hungry", "tired"]
POOLING_TEMPERATURE = 0.7
MAX_INSTANCES = 10
FALLBACK_MODEL_SHA256 = (
    "17d71f00e8776b8d845012e7c2b61d2a6c5c09e3f9c185e82ef4f9abbc38d2ba"
)
FALLBACK_TYPE_TAIL_SHA256 = (
    "193e392cd13456b878023fab555753eae43ba6f3905f73515b707a335e5bf713"
)
RUNTIME_CONFIG_PATH = Path(__file__).resolve().with_name("runtime_config.json")
RUNTIME_CONFIG = (
    json.loads(RUNTIME_CONFIG_PATH.read_text(encoding="utf-8"))
    if RUNTIME_CONFIG_PATH.is_file()
    else {}
)
EXPECTED_MODEL_SHA256 = RUNTIME_CONFIG.get(
    "type_model_sha256",
    FALLBACK_MODEL_SHA256,
)
EXPECTED_TYPE_TAIL_SHA256 = RUNTIME_CONFIG.get(
    "type_tail_sha256",
    FALLBACK_TYPE_TAIL_SHA256,
)
PACKAGED_MODEL = (
    Path(__file__).resolve().with_name("efficientat_mn10_cry_type_instance.onnx")
)
PACKAGED_LABEL_MAP = Path(__file__).resolve().with_name("cry_type_label_map.json")
REPOSITORY_ARTIFACT_ROOT = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "efficientat_mn10_type_dbl_tier12_v3"
)
REPOSITORY_MODEL = (
    REPOSITORY_ARTIFACT_ROOT / "efficientat_mn10_cry_type_dbl_tier12_v3_instance.onnx"
)
REPOSITORY_LABEL_MAP = REPOSITORY_ARTIFACT_ROOT / "label_map.json"
DEFAULT_MODEL = PACKAGED_MODEL if PACKAGED_MODEL.is_file() else REPOSITORY_MODEL
DEFAULT_LABEL_MAP = (
    PACKAGED_LABEL_MAP if PACKAGED_LABEL_MAP.is_file() else REPOSITORY_LABEL_MAP
)
PACKAGED_TYPE_TAIL = (
    Path(__file__).resolve().with_name("efficientat_mn10_cry_type_tail.onnx")
)
REPOSITORY_TYPE_TAIL = (
    Path(__file__).resolve().parents[2]
    / "raspberry_detection_model"
    / "artifacts"
    / "efficientat_mn10_shared_prefix_v1"
    / PACKAGED_TYPE_TAIL.name
)
DEFAULT_TYPE_TAIL = (
    PACKAGED_TYPE_TAIL if PACKAGED_TYPE_TAIL.is_file() else REPOSITORY_TYPE_TAIL
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    shifted = values - values.max()
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum()


def log_mean_exp_pool(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Match the training-time bag pooling over instance logits."""
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError(f"Expected non-empty [instances, classes], got {values.shape}")
    scaled = values / temperature
    maximum = scaled.max(axis=0)
    pooled = maximum + np.log(np.exp(scaled - maximum).mean(axis=0))
    return (temperature * pooled).astype(np.float64)


def limited_temporal_instances(
    waveform: np.ndarray,
) -> tuple[np.ndarray, list[float]]:
    instances, starts = temporal_instances(waveform)
    if len(instances) <= MAX_INSTANCES:
        return instances, starts
    indices = np.linspace(0, len(instances) - 1, MAX_INSTANCES).round().astype(int)
    return instances[indices], [starts[int(index)] for index in indices]


class CryTypeClassifier:
    def __init__(
        self,
        model_path: Path,
        label_map_path: Path,
        *,
        threads: int,
        verify_model: bool,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        if not label_map_path.is_file():
            raise FileNotFoundError(label_map_path)

        metadata = json.loads(label_map_path.read_text(encoding="utf-8"))
        labels = list(metadata.get("labels", []))
        if labels != LABELS:
            raise RuntimeError(f"Unexpected label order: {labels}")
        self.temperature = float(metadata["temperature"])
        # Keep training calibration immutable while honoring deployment policy.
        self.abstention_threshold = float(
            RUNTIME_CONFIG.get(
                "type_abstention_threshold", metadata["abstention_threshold"]
            )
        )
        if self.temperature <= 0.0:
            raise RuntimeError("Calibration temperature must be positive")
        if not 0.0 <= self.abstention_threshold <= 1.0:
            raise RuntimeError("Abstention threshold must be between zero and one")

        model_digest = sha256(model_path)
        expected_digests = {EXPECTED_MODEL_SHA256, EXPECTED_TYPE_TAIL_SHA256}
        if verify_model and model_digest not in expected_digests:
            raise RuntimeError(
                "Cry-type model SHA-256 mismatch. Use --allow-unverified-model "
                "only when intentionally testing another export.\n"
                f"Expected one of: {sorted(expected_digests)}\nReceived: {model_digest}"
            )

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # The exported EfficientAT head declares [batch, classes] but returns a
        # harmless leading singleton axis for dynamic batches. The runtime
        # validates and normalizes that axis below, so suppress the repetitive
        # ONNX Runtime shape warning in live receiver logs.
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        model_input = self.session.get_inputs()[0]
        model_output = self.session.get_outputs()[0]
        if model_input.name not in {"mel_spectrogram", "shared_embedding"}:
            raise RuntimeError(f"Unexpected model input: {model_input.name}")
        if model_output.name != "type_logits":
            raise RuntimeError(f"Unexpected model output: {model_output.name}")
        self.input_name = model_input.name
        self.output_name = model_output.name
        self.model_path = model_path
        self.model_sha256 = model_digest
        self.label_map_path = label_map_path

    def classify(self, waveform: np.ndarray) -> dict[str, Any]:
        return self.classify_prepared(
            prepare_efficientat_input(waveform),
            frontend_reused=False,
        )

    def classify_prepared(
        self,
        prepared: PreparedEfficientATInput,
        *,
        frontend_reused: bool = True,
    ) -> dict[str, Any]:
        """Classify frontend features already prepared for the binary detector."""
        if self.input_name != "mel_spectrogram":
            raise RuntimeError("This type-classifier tail requires classify_encoded()")
        features, starts = self._limit_values(prepared.features, prepared.starts)
        return self.classify_features(
            features,
            starts,
            audio_duration_s=prepared.audio_duration_s,
            frontend_ms=0.0 if frontend_reused else prepared.frontend_ms,
            preprocessing_ms=(0.0 if frontend_reused else prepared.preprocessing_ms),
            frontend_reused=frontend_reused,
        )

    def classify_encoded(
        self,
        encoded: EncodedEfficientATInput,
    ) -> dict[str, Any]:
        """Classify a cached shared-prefix activation without rerunning the encoder."""
        if self.input_name != "shared_embedding":
            raise RuntimeError("This full type classifier requires classify_prepared()")
        validate_encoded_input(encoded)
        embeddings, starts = self._limit_values(encoded.embeddings, encoded.starts)
        return self._classify_values(
            embeddings,
            starts,
            audio_duration_s=encoded.audio_duration_s,
            frontend_ms=0.0,
            preprocessing_ms=0.0,
            frontend_reused=True,
            shared_prefix_ms=encoded.shared_prefix_ms,
            shared_prefix_reused=True,
            inference_mode="shared_prefix_tail",
        )

    @staticmethod
    def _limit_values(
        values: np.ndarray,
        starts: list[float] | tuple[float, ...],
    ) -> tuple[np.ndarray, list[float]]:
        selected_starts = list(starts)
        if len(values) <= MAX_INSTANCES:
            return values, selected_starts
        indices = np.linspace(0, len(values) - 1, MAX_INSTANCES).round().astype(int)
        return values[indices], [selected_starts[int(index)] for index in indices]

    def classify_instances(
        self,
        instances: np.ndarray,
        starts: list[float],
        *,
        audio_duration_s: float,
        started: float | None = None,
    ) -> dict[str, Any]:
        """Classify pre-windowed audio, primarily for exact parity validation."""
        if started is None:
            started = time.perf_counter()
        instances = np.asarray(instances, dtype=np.float32)
        if instances.ndim != 2 or not len(instances):
            raise ValueError(
                f"Expected non-empty [instances, samples], got {instances.shape}"
            )
        if len(starts) != len(instances):
            raise ValueError("Every instance must have a start time")

        frontend_started = time.perf_counter()
        features = np.stack(
            [efficientat_spectrogram(instance) for instance in instances]
        )
        frontend_ms = (time.perf_counter() - frontend_started) * 1000.0

        return self.classify_features(
            features,
            starts,
            audio_duration_s=audio_duration_s,
            frontend_ms=frontend_ms,
            frontend_reused=False,
            started=started,
        )

    def classify_features(
        self,
        features: np.ndarray,
        starts: list[float] | tuple[float, ...],
        *,
        audio_duration_s: float,
        frontend_ms: float = 0.0,
        preprocessing_ms: float | None = None,
        frontend_reused: bool = True,
        started: float | None = None,
    ) -> dict[str, Any]:
        """Classify a compatible batch of precomputed EfficientAT features."""
        if self.input_name != "mel_spectrogram":
            raise RuntimeError("This type-classifier tail requires classify_encoded()")
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 4 or features.shape[1:] != (1, N_MELS, 200):
            raise ValueError(
                "Expected EfficientAT features with shape [instances, 1, 128, 200], "
                f"got {features.shape}"
            )
        if not len(features):
            raise ValueError("Expected at least one EfficientAT feature")
        if len(starts) != len(features):
            raise ValueError("Every EfficientAT feature must have a start time")
        return self._classify_values(
            features,
            starts,
            audio_duration_s=audio_duration_s,
            frontend_ms=frontend_ms,
            preprocessing_ms=preprocessing_ms,
            frontend_reused=frontend_reused,
            shared_prefix_ms=0.0,
            shared_prefix_reused=False,
            inference_mode="full_model",
            started=started,
        )

    def _classify_values(
        self,
        values: np.ndarray,
        starts: list[float] | tuple[float, ...],
        *,
        audio_duration_s: float,
        frontend_ms: float,
        preprocessing_ms: float | None,
        frontend_reused: bool,
        shared_prefix_ms: float,
        shared_prefix_reused: bool,
        inference_mode: str,
        started: float | None = None,
    ) -> dict[str, Any]:
        processing_started = time.perf_counter()
        inference_started = time.perf_counter()
        instance_logits = self.session.run(
            [self.output_name], {self.input_name: values}
        )[0]
        tail_inference_ms = (time.perf_counter() - inference_started) * 1000.0

        # EfficientAT's exported head retains a leading singleton axis when the
        # dynamic ONNX batch contains more than one instance. Colab's one-item
        # parity input cannot expose this shape quirk, so normalize it here and
        # reject any other unexpected layout.
        if instance_logits.ndim == 3 and instance_logits.shape[0] == 1:
            instance_logits = instance_logits[0]
        expected_shape = (len(values), len(LABELS))
        if instance_logits.shape != expected_shape:
            raise RuntimeError(
                f"Unexpected type-logit shape {instance_logits.shape}; "
                f"expected {expected_shape}"
            )

        bag_logits = log_mean_exp_pool(instance_logits, POOLING_TEMPERATURE)
        probabilities = softmax(bag_logits / self.temperature)
        predicted_index = int(probabilities.argmax())
        confidence = float(probabilities[predicted_index])
        accepted = confidence >= self.abstention_threshold

        return {
            "accepted": accepted,
            "label": LABELS[predicted_index] if accepted else "unknown",
            "candidate_label": LABELS[predicted_index],
            "confidence": confidence,
            "abstention_threshold": self.abstention_threshold,
            "temperature": self.temperature,
            "probabilities": {
                label: float(probability)
                for label, probability in zip(LABELS, probabilities, strict=True)
            },
            "instance_predictions": [
                {
                    "start_s": start,
                    "end_s": start + INSTANCE_SECONDS,
                    "candidate_label": LABELS[int(logits.argmax())],
                    "logits": {
                        label: float(value)
                        for label, value in zip(LABELS, logits, strict=True)
                    },
                }
                for start, logits in zip(starts, instance_logits, strict=True)
            ],
            "audio_duration_s": audio_duration_s,
            "frontend_ms": frontend_ms,
            "frontend_reused": frontend_reused,
            "shared_prefix_ms": shared_prefix_ms,
            "shared_prefix_reused": shared_prefix_reused,
            "tail_inference_ms": tail_inference_ms,
            "inference_ms": tail_inference_ms,
            "inference_mode": inference_mode,
            "total_ms": (
                (time.perf_counter() - started) * 1000.0
                if started is not None
                else (frontend_ms if preprocessing_ms is None else preprocessing_ms)
                + (time.perf_counter() - processing_started) * 1000.0
            ),
        }


def display_result(result: dict[str, Any], *, json_output: bool) -> None:
    if json_output:
        print(json.dumps(result, sort_keys=True), flush=True)
        return
    status = "TYPE" if result["accepted"] else "UNKNOWN"
    print(
        f"{status:7s} label={result['label']} "
        f"candidate={result['candidate_label']} "
        f"confidence={result['confidence']:.6f} "
        f"threshold={result['abstention_threshold']:.6f} "
        f"latency={result['total_ms']:.1f}ms",
        flush=True,
    )
    scores = " ".join(
        f"{label}={probability:.4f}"
        for label, probability in result["probabilities"].items()
    )
    print(f"  probabilities {scores}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="+", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--label-map", type=Path, default=DEFAULT_LABEL_MAP)
    parser.add_argument(
        "--threads",
        type=int,
        default=max(1, min(4, os.cpu_count() or 1)),
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--allow-unverified-model", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    classifier = CryTypeClassifier(
        args.model.resolve(),
        args.label_map.resolve(),
        threads=args.threads,
        verify_model=not args.allow_unverified_model,
    )
    for path in args.wav:
        result = classifier.classify(load_wav(path))
        if len(args.wav) > 1 and not args.json:
            print(path, flush=True)
        display_result(result, json_output=args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
