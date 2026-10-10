from __future__ import annotations

import sys
import io
import contextlib
import inspect
import sqlite3
import struct
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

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
    def test_main_acknowledges_only_persisted_clips_and_skips_exact_retries(
        self,
    ) -> None:
        for fail_commit, duplicate in ((False, False), (True, False), (False, True)):
            with (
                self.subTest(fail_commit=fail_commit, duplicate=duplicate),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = Path(directory)
                with patch.object(
                    sys,
                    "argv",
                    [
                        "receiver",
                        "--once",
                        "--disable-type-classifier",
                        "--event-db",
                        str(path / "events.sqlite3"),
                    ],
                ):
                    args = receiver.parse_args()
                store = EventStore(args.event_db)
                worker = Mock()
                data = io.BytesIO(
                    struct.pack(
                        "<4sIHHIIffII", b"PCM2", 16000, 1, 16, 4, 0, 0.8, 0.5, 1, 42
                    )
                    + b"\0" * 8
                )
                connection = Mock()
                connection.__enter__ = Mock(return_value=connection)
                def connection_closed(*_):
                    frame = inspect.currentframe()
                    while frame.f_code is not receiver.main.__code__:
                        frame = frame.f_back
                    self.assertIsNone(frame.f_locals["payload"])
                    return False

                connection.__exit__ = Mock(side_effect=connection_closed)
                connection.recv.side_effect = data.read
                connection.gettimeout.return_value = 15.0
                server = Mock()
                server.__enter__ = Mock(return_value=server)
                server.__exit__ = Mock(return_value=False)
                server.accept.return_value = connection, ("192.0.2.1", 1000)
                from datetime import datetime, timezone

                record = {
                    "received_at_utc": datetime.now(timezone.utc).isoformat(),
                    "esp32": {"sequence": 42, "duration_seconds": 4 / 16000},
                    "raspberry_detector": {
                        "cry_detected": True,
                        "score": 0.9,
                        "threshold": 0.5,
                    },
                    "cry_type_classifier": None,
                }
                persisted_at_ack = []
                connection.sendall.side_effect = lambda _: persisted_at_ack.append(
                    duplicate or store.has_clip(record["clip_id"])
                )
                with (
                    patch.object(receiver, "parse_args", return_value=args),
                    patch.object(receiver, "EventStore", return_value=store),
                    patch.object(receiver, "MqttOutboxWorker", return_value=worker),
                    patch.object(
                        receiver,
                        "mqtt_credentials_from_environment",
                        return_value=("synthetic", "synthetic"),
                    ),
                    patch.object(receiver, "CryDetector", return_value=FakeDetector()),
                    patch.object(
                        receiver,
                        "SharedEfficientATEncoder",
                        return_value=FakeSharedEncoder(),
                    ),
                    patch.object(receiver.socket, "socket", return_value=server),
                    patch.object(
                        receiver, "classify_clip", return_value=record
                    ) as classify,
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    if fail_commit:
                        store.handle_inference = Mock(
                            side_effect=OSError("synthetic disk failure")
                        )
                    if duplicate:
                        store.has_clip = Mock(return_value=True)
                    self.assertEqual(receiver.main(), 0)
                if fail_commit:
                    connection.sendall.assert_not_called()
                    self.assertEqual(persisted_at_ack, [])
                else:
                    connection.sendall.assert_called_once_with(b"CMO2")
                    self.assertEqual(persisted_at_ack, [True])
                if duplicate:
                    classify.assert_not_called()
                with sqlite3.connect(args.event_db) as db:
                    self.assertEqual(
                        db.execute("SELECT count(*) FROM clips").fetchone()[0],
                        int(not fail_commit and not duplicate),
                    )

    def test_type_failure_preserves_confirmed_event(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            store = EventStore(path / "events.sqlite3")
            classifier = CountingTypeClassifier()
            try:
                with (
                    patch.object(
                        classifier,
                        "classify_encoded",
                        side_effect=RuntimeError("synthetic model failure"),
                    ),
                    self.assertLogs(level="ERROR"),
                ):
                    record = receiver.classify_clip(
                        detector=FakeDetector(),
                        type_classifier=classifier,
                        shared_encoder=FakeSharedEncoder(),
                        client_address=("192.0.2.1", 1000),
                        esp32_metadata={
                            "sample_rate_hz": 16000,
                            "channels": 1,
                            "bits_per_sample": 16,
                            "duration_seconds": 1,
                            "sequence": 1,
                        },
                        payload=np.zeros(16000, dtype="<i2").tobytes(),
                        event_store=store,
                    )
                transition = store.handle_inference(record)
                self.assertEqual(record["cry_type_status"], "failed_classifier")
                self.assertTrue(record["raspberry_detector"]["cry_detected"])
                self.assertEqual(transition["state"], "confirmed")
            finally:
                store.close()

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
            self.assertEqual(
                {path.name for path in temp.iterdir()} - {"events.sqlite3-wal", "events.sqlite3-shm"},
                {"events.sqlite3"}
            )



if __name__ == "__main__":
    unittest.main()
