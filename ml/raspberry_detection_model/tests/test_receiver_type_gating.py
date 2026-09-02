from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

RUNTIME = Path(__file__).resolve().parents[1] / "raspberry_pi"
sys.path.insert(0, str(RUNTIME))


def load_receiver_module():
    detector_runtime = types.ModuleType("run_cry_detector")
    detector_runtime.DEFAULT_BINARY_TAIL = Path("binary-tail.onnx")
    detector_runtime.DEFAULT_SHARED_PREFIX = Path("shared-prefix.onnx")
    detector_runtime.THRESHOLDS = {"balanced": 0.5}
    detector_runtime.CryDetector = object
    detector_runtime.SharedEfficientATEncoder = object

    type_runtime = types.ModuleType("run_cry_type_classifier")
    type_runtime.DEFAULT_LABEL_MAP = Path("labels.json")
    type_runtime.DEFAULT_TYPE_TAIL = Path("type-tail.onnx")
    type_runtime.CryTypeClassifier = object

    with patch.dict(
        sys.modules,
        {
            "run_cry_detector": detector_runtime,
            "run_cry_type_classifier": type_runtime,
        },
    ):
        sys.modules.pop("receive_esp32_clips", None)
        import receive_esp32_clips

    return receive_esp32_clips


receiver = load_receiver_module()
from cry_event_service import EventStore  # noqa: E402


class FakeDetector:
    model_path = Path("/models/detector.onnx")
    model_sha256 = "detector-test"

    def __init__(self) -> None:
        self.prepared = object()

    def prepare(self, waveform: np.ndarray) -> object:
        return self.prepared

    def score_encoded(self, encoded: object) -> dict:
        return {
            "cry_detected": True,
            "score": 0.9,
            "threshold": 0.5,
            "total_ms": 1.0,
            "instance_scores": [],
        }


class FakeSharedEncoder:
    model_path = Path("/models/shared-prefix.onnx")
    model_sha256 = "shared-prefix-test"

    def __init__(self) -> None:
        self.encoded = object()
        self.prepared_inputs: list[object] = []

    def encode(self, prepared: object) -> object:
        self.prepared_inputs.append(prepared)
        return self.encoded


class CountingTypeClassifier:
    def __init__(self) -> None:
        self.calls = 0
        self.encoded_inputs: list[object] = []

    def classify_encoded(self, encoded: object) -> dict:
        self.calls += 1
        self.encoded_inputs.append(encoded)
        return {
            "label": "hungry",
            "candidate_label": "hungry",
            "confidence": 0.8,
            "accepted": True,
            "total_ms": 1.0,
            "probabilities": {"hungry": 0.8},
        }


class ReceiverTypeGatingTest(unittest.TestCase):
    def test_type_model_runs_once_per_open_episode(self) -> None:
        with tempfile.TemporaryDirectory() as temp_name:
            temp = Path(temp_name)
            store = EventStore(temp / "events.sqlite3", episode_gap_seconds=15.0)
            classifier = CountingTypeClassifier()
            detector = FakeDetector()
            shared_encoder = FakeSharedEncoder()
            metadata = {
                "protocol": "PCM2",
                "sample_rate_hz": 16000,
                "channels": 1,
                "bits_per_sample": 16,
                "sample_count": 16000,
                "duration_seconds": 1.0,
                "sequence": 1,
                "esp32_trigger_score": 0.8,
            }
            payload = np.zeros(16000, dtype="<i2").tobytes()

            try:
                first = receiver.classify_clip(
                    detector=detector,
                    type_classifier=classifier,
                    shared_encoder=shared_encoder,
                    client_address=("192.0.2.1", 1000),
                    esp32_metadata=metadata,
                    payload=payload,
                    output_dir=temp,
                    event_log_path=temp / "events.jsonl",
                    save_audio=False,
                    event_store=store,
                )
                store.handle_inference(first)

                metadata["sequence"] = 2
                second = receiver.classify_clip(
                    detector=detector,
                    type_classifier=classifier,
                    shared_encoder=shared_encoder,
                    client_address=("192.0.2.1", 1001),
                    esp32_metadata=metadata,
                    payload=payload,
                    output_dir=temp,
                    event_log_path=temp / "events.jsonl",
                    save_audio=False,
                    event_store=store,
                )
                store.handle_inference(second)
            finally:
                store.close()

            self.assertEqual(classifier.calls, 1)
            self.assertEqual(
                shared_encoder.prepared_inputs,
                [detector.prepared, detector.prepared],
            )
            self.assertEqual(classifier.encoded_inputs, [shared_encoder.encoded])
            self.assertEqual(
                first["cry_type_status"], "classified_initial_episode_clip"
            )
            self.assertEqual(second["cry_type_status"], "skipped_active_episode")
            self.assertIsNone(second["cry_type_classifier"])


if __name__ == "__main__":
    unittest.main()
