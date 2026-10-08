from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
PRODUCTION_CONFIG = (
    ROOT / "system/automation/deployment/docker/receiver/type-runtime-config.json"
)
HAS_RUNTIME = importlib.util.find_spec("onnxruntime") is not None


@unittest.skipUnless(HAS_RUNTIME, "onnxruntime is not installed")
class TypeConfidencePolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        sys.path.insert(0, str(ROOT / "ml/raspberry_detection_model/raspberry_pi"))
        sys.path.insert(0, str(ROOT / "ml/raspberry_classification_model/raspberry_pi"))
        import run_cry_type_classifier

        cls.runtime = run_cry_type_classifier

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        self.model = directory / "model.onnx"
        self.model.write_bytes(b"mock session model")
        self.labels = directory / "label_map.json"
        self.metadata = {
            "labels": self.runtime.LABELS,
            "temperature": 1.1349635465974404,
            "abstention_threshold": 0.35938505784274605,
        }
        self.labels.write_text(json.dumps(self.metadata))

    def classify(self, config: dict, confidence: float) -> dict:
        probabilities = np.full(5, (1.0 - confidence) / 4)
        probabilities[1] = confidence
        logits = np.log(probabilities)[None, :] * self.metadata["temperature"]
        session = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="mel_spectrogram")],
            get_outputs=lambda: [SimpleNamespace(name="type_logits")],
            run=lambda *_: [logits],
        )
        with (
            patch.dict(self.runtime.RUNTIME_CONFIG, config, clear=True),
            patch.object(self.runtime.ort, "InferenceSession", return_value=session),
        ):
            classifier = self.runtime.CryTypeClassifier(
                self.model, self.labels, threads=1, verify_model=False
            )
        return classifier.classify_features(
            np.zeros((1, 1, 128, 200), dtype=np.float32), [0.0], audio_duration_s=2.0
        )

    def test_production_policy_abstains_below_70_percent(self) -> None:
        config = json.loads(PRODUCTION_CONFIG.read_text())
        for confidence, accepted in (
            (0.487597, False),
            (0.6999, False),
            (0.7001, True),
            (0.846154, True),
        ):
            with self.subTest(confidence=confidence):
                result = self.classify(config, confidence)
                self.assertEqual(result["abstention_threshold"], 0.70)
                self.assertEqual(result["accepted"], accepted)
                self.assertEqual(
                    result["label"], "burping" if accepted else "unknown"
                )
                self.assertEqual(result["candidate_label"], "burping")
                self.assertAlmostEqual(result["confidence"], confidence)
                self.assertEqual(result["temperature"], self.metadata["temperature"])
        self.assertEqual(json.loads(self.labels.read_text()), self.metadata)

    def test_offline_evaluation_keeps_artifact_calibration(self) -> None:
        result = self.classify({}, 0.487597)
        self.assertEqual(
            result["abstention_threshold"], self.metadata["abstention_threshold"]
        )
        self.assertTrue(result["accepted"])
        self.assertEqual(result["label"], "burping")

    def test_invalid_deployment_threshold_is_rejected(self) -> None:
        for threshold in (-0.1, 1.1, float("nan")):
            with (
                self.subTest(threshold=threshold),
                self.assertRaisesRegex(RuntimeError, "Abstention threshold"),
            ):
                self.classify({"type_abstention_threshold": threshold}, 0.8)


if __name__ == "__main__":
    unittest.main()
