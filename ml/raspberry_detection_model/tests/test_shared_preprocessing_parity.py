from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
DETECTOR_RUNTIME = REPO_ROOT / "ml" / "raspberry_detection_model" / "raspberry_pi"
TYPE_RUNTIME = REPO_ROOT / "ml" / "raspberry_classification_model" / "raspberry_pi"
DETECTOR_MODEL = (
    REPO_ROOT
    / "ml"
    / "raspberry_detection_model"
    / "artifacts"
    / "efficientat_mn10_binary_v2"
    / "efficientat_mn10_cry_instance.onnx"
)
TYPE_ARTIFACT_ROOT = (
    REPO_ROOT
    / "ml"
    / "raspberry_classification_model"
    / "artifacts"
    / "efficientat_mn10_type_dbl_tier12_v3"
)
TYPE_MODEL = (
    TYPE_ARTIFACT_ROOT / "efficientat_mn10_cry_type_dbl_tier12_v3_instance.onnx"
)
TYPE_LABEL_MAP = TYPE_ARTIFACT_ROOT / "label_map.json"

HAS_RUNTIME = importlib.util.find_spec("onnxruntime") is not None
HAS_ONNX = importlib.util.find_spec("onnx") is not None
HAS_ARTIFACTS = all(
    path.is_file() for path in (DETECTOR_MODEL, TYPE_MODEL, TYPE_LABEL_MAP)
)


@unittest.skipUnless(HAS_RUNTIME, "onnxruntime is not installed")
@unittest.skipUnless(HAS_ARTIFACTS, "Raspberry ONNX artifacts are not available")
class SharedPreprocessingParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        sys.path.insert(0, str(TYPE_RUNTIME))
        sys.path.insert(0, str(DETECTOR_RUNTIME))

        from run_cry_detector import THRESHOLDS, CryDetector
        from run_cry_type_classifier import CryTypeClassifier

        cls.CryDetector = CryDetector
        cls.CryTypeClassifier = CryTypeClassifier
        from run_cry_detector import SharedEfficientATEncoder

        cls.SharedEfficientATEncoder = SharedEfficientATEncoder
        cls.detector = CryDetector(
            DETECTOR_MODEL,
            threshold=THRESHOLDS["balanced"],
            threads=1,
            verify_model=True,
        )
        cls.classifier = CryTypeClassifier(
            TYPE_MODEL,
            TYPE_LABEL_MAP,
            threads=1,
            verify_model=True,
        )

    def test_shared_features_match_independent_model_paths(self) -> None:
        sample_rate = 16_000
        duration_s = 5.0
        timeline = np.arange(round(sample_rate * duration_s), dtype=np.float32)
        waveform = (
            0.12 * np.sin(2.0 * np.pi * 340.0 * timeline / sample_rate)
            + 0.04 * np.sin(2.0 * np.pi * 910.0 * timeline / sample_rate)
        ).astype(np.float32)

        separate_detector = self.detector.score(waveform)
        separate_classifier = self.classifier.classify(waveform)

        prepared = self.detector.prepare(waveform)
        shared_detector = self.detector.score_prepared(prepared)
        shared_classifier = self.classifier.classify_prepared(prepared)

        detector_fields = (
            "cry_detected",
            "score",
            "threshold",
            "instance_scores",
            "audio_duration_s",
            "audio_rms",
        )
        for field in detector_fields:
            self.assertEqual(separate_detector[field], shared_detector[field])

        classifier_fields = (
            "accepted",
            "label",
            "candidate_label",
            "confidence",
            "abstention_threshold",
            "temperature",
            "probabilities",
            "instance_predictions",
            "audio_duration_s",
        )
        for field in classifier_fields:
            self.assertEqual(separate_classifier[field], shared_classifier[field])

        self.assertFalse(separate_classifier["frontend_reused"])
        self.assertTrue(shared_classifier["frontend_reused"])
        self.assertEqual(shared_classifier["frontend_ms"], 0.0)

    @unittest.skipUnless(HAS_ONNX, "onnx is not installed")
    def test_extracted_prefix_and_tails_match_full_models(self) -> None:
        sys.path.insert(0, str(DETECTOR_RUNTIME.parent))
        from build_shared_onnx_pipeline import build_pipeline

        sample_rate = 16_000
        timeline = np.arange(sample_rate * 5, dtype=np.float32)
        waveform = (
            0.11 * np.sin(2.0 * np.pi * 410.0 * timeline / sample_rate)
            + 0.03 * np.sin(2.0 * np.pi * 1_150.0 * timeline / sample_rate)
        ).astype(np.float32)
        prepared = self.detector.prepare(waveform)
        full_detector = self.detector.score_prepared(prepared)
        full_classifier = self.classifier.classify_prepared(prepared)

        with tempfile.TemporaryDirectory() as temporary_name:
            output_dir = Path(temporary_name)
            manifest = build_pipeline(DETECTOR_MODEL, TYPE_MODEL, output_dir)
            prefix_path = (
                output_dir / manifest["artifacts"]["shared_prefix"]["filename"]
            )
            binary_path = output_dir / manifest["artifacts"]["binary_tail"]["filename"]
            type_path = output_dir / manifest["artifacts"]["type_tail"]["filename"]

            encoder = self.SharedEfficientATEncoder(
                prefix_path,
                threads=1,
                verify_model=True,
            )
            detector = self.CryDetector(
                binary_path,
                threshold=full_detector["threshold"],
                threads=1,
                verify_model=True,
            )
            classifier = self.CryTypeClassifier(
                type_path,
                TYPE_LABEL_MAP,
                threads=1,
                verify_model=True,
            )
            encoded = encoder.encode(prepared)
            split_detector = detector.score_encoded(encoded)
            split_classifier = classifier.classify_encoded(encoded)

        self.assertEqual(full_detector["cry_detected"], split_detector["cry_detected"])
        self.assertAlmostEqual(
            full_detector["score"], split_detector["score"], delta=1e-8
        )
        self.assertEqual(
            full_classifier["candidate_label"], split_classifier["candidate_label"]
        )
        self.assertEqual(full_classifier["accepted"], split_classifier["accepted"])
        np.testing.assert_allclose(
            list(full_classifier["probabilities"].values()),
            list(split_classifier["probabilities"].values()),
            rtol=0.0,
            atol=2e-6,
        )
        for full_instance, split_instance in zip(
            full_classifier["instance_predictions"],
            split_classifier["instance_predictions"],
            strict=True,
        ):
            np.testing.assert_allclose(
                list(full_instance["logits"].values()),
                list(split_instance["logits"].values()),
                rtol=0.0,
                atol=2e-6,
            )
        self.assertTrue(split_classifier["shared_prefix_reused"])


if __name__ == "__main__":
    unittest.main()
