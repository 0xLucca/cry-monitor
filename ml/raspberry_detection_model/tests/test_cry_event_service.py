from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[1] / "raspberry_pi"
sys.path.insert(0, str(RUNTIME))

from cry_event_service import EventStore  # noqa: E402


def inference(at: datetime, *, cry: bool, score: float = 0.9) -> dict:
    return {
        "received_at_utc": at.isoformat(),
        "client": {"host": "192.0.2.1", "port": 1000},
        "model_path": "/models/efficientat_mn10_cry_instance.onnx",
        "model_sha256": "test",
        "esp32": {
            "sequence": 42,
            "duration_seconds": 5.0,
            "esp32_trigger_score": 0.75,
        },
        "raspberry_detector": {
            "cry_detected": cry,
            "score": score,
            "threshold": 0.182690,
        },
        "cry_type_classifier": (
            {
                "label": "tired",
                "candidate_label": "tired",
                "confidence": 0.81,
                "accepted": True,
            }
            if cry
            else None
        ),
    }


class EventStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.database = Path(self.temp.name) / "events.sqlite3"
        self.store = EventStore(self.database, episode_gap_seconds=15.0)
        self.start = datetime(2026, 8, 11, 20, 0, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        self.store.close()
        self.temp.cleanup()

    def rows(self, table: str) -> list[sqlite3.Row]:
        connection = sqlite3.connect(self.database)
        connection.row_factory = sqlite3.Row
        try:
            return connection.execute(f"SELECT * FROM {table}").fetchall()
        finally:
            connection.close()

    def test_rejected_candidate_keeps_only_retry_identity(self) -> None:
        transition = self.store.handle_inference(inference(self.start, cry=False))

        self.assertIsNone(transition)
        self.assertEqual(len(self.rows("clips")), 1)
        self.assertEqual(set(self.rows("clips")[0].keys()), {"clip_id"})
        self.assertEqual(self.rows("events"), [])
        self.assertEqual(self.rows("mqtt_outbox"), [])

    def test_only_episode_summary_is_persisted(self) -> None:
        record = inference(self.start, cry=True)
        record["wav_path"] = "/private/obsolete.wav"
        record["private_debug"] = "do-not-store-this"
        transition = self.store.handle_inference(record)
        self.assertFalse(transition["audio_available"])
        self.assertEqual(transition["detector"]["score"], 0.9)
        self.assertEqual(transition["detector"]["threshold"], 0.182690)
        self.assertEqual(len(self.rows("events")), 1)
        self.assertEqual(set(self.rows("clips")[0].keys()), {"clip_id"})
        with sqlite3.connect(self.database) as db:
            dump = "\n".join(db.iterdump())
        self.assertNotIn("obsolete.wav", dump)
        self.assertNotIn("do-not-store-this", dump)
        self.assertNotIn("inference_record_json", dump)

    def test_legacy_database_preserves_episodes_delivery_and_retry_ids(self) -> None:
        first = inference(self.start, cry=True)
        first["cry_type_classifier"]["label"] = "unknown"
        first["cry_type_classifier"]["accepted"] = False
        first["clip_id"] = "clip-legacy-first"
        second = inference(self.start + timedelta(seconds=5), cry=True, score=0.7)
        second["cry_type_classifier"] = None
        second["clip_id"] = "clip-legacy-last"
        event_id = self.store.handle_inference(first)["event_id"]
        self.store.handle_inference(second)
        self.store.acknowledge_notification(event_id, {
            "schema_version": 1, "event_id": event_id, "status": "delivered",
        })
        self.store.expire_events(self.start + timedelta(seconds=21))
        outbox_before = [dict(row) for row in self.rows("mqtt_outbox")]
        self.store.close()
        with sqlite3.connect(self.database) as db:
            for column in ("type_candidate", "detector_score", "detector_threshold", "detector_model_version"):
                db.execute(f"ALTER TABLE events DROP COLUMN {column}")
            db.execute("DROP TABLE clips")
            db.execute("""CREATE TABLE clips (
                clip_id TEXT PRIMARY KEY, event_id TEXT REFERENCES events(event_id),
                received_at TEXT, sequence INTEGER, audio_path TEXT, audio_sha256 TEXT,
                duration_s REAL, esp32_score REAL, detector_score REAL,
                detector_threshold REAL, cry_detected INTEGER, type_result_json TEXT,
                inference_record_json TEXT
            )""")
            for record in (first, second):
                db.execute("INSERT INTO clips VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                    record["clip_id"], event_id, record["received_at_utc"], 42,
                    "/private/legacy.wav", "old-audio-hash", 5, 0.75,
                    record["raspberry_detector"]["score"], 0.182690, 1,
                    json.dumps(record["cry_type_classifier"]), json.dumps(record),
                ))
        # Failed migration rolls back DDL and leaves the original database usable.
        with sqlite3.connect(self.database) as db:
            db.execute("UPDATE clips SET inference_record_json='invalid-json' WHERE clip_id=?", (second["clip_id"],))
        with self.assertRaises(json.JSONDecodeError):
            EventStore(self.database)
        with sqlite3.connect(self.database) as db:
            columns = {row[1] for row in db.execute("PRAGMA table_info(events)")}
            self.assertNotIn("type_candidate", columns)
            self.assertEqual(db.execute("SELECT count(*) FROM clips").fetchone()[0], 2)
            db.execute("UPDATE clips SET inference_record_json=? WHERE clip_id=?", (json.dumps(second), second["clip_id"]))
        self.store = EventStore(self.database, episode_gap_seconds=15.0)
        payload = self.store._event_payload(event_id)
        self.assertEqual(payload["state"], "ended")
        self.assertEqual(payload["cry_type"]["label"], "unknown")
        self.assertEqual(payload["cry_type"]["candidate_label"], "tired")
        self.assertEqual(payload["detector"]["score"], 0.7)
        self.assertEqual(payload["detector"]["threshold"], 0.182690)
        self.assertEqual(payload["detector"]["model_version"], "efficientat_mn10_cry_instance")
        self.assertFalse(payload["audio_available"])
        self.assertEqual([dict(row) for row in self.rows("mqtt_outbox")], outbox_before)
        self.assertEqual(len(self.rows("notification_deliveries")), 1)
        self.assertTrue(self.store.has_clip(first["clip_id"]))
        self.assertTrue(self.store.has_clip(second["clip_id"]))
        self.assertEqual(set(self.rows("clips")[0].keys()), {"clip_id"})
        self.assertIsNone(self.store.handle_inference(first))
        self.assertEqual(self.store.handle_inference(
            inference(self.start + timedelta(seconds=30), cry=True)
        )["state"], "confirmed")

    def test_repeated_confirmations_form_one_episode_and_end_once(self) -> None:
        first = self.store.handle_inference(inference(self.start, cry=True))
        second = self.store.handle_inference(
            inference(self.start + timedelta(seconds=5), cry=True, score=0.95)
        )
        ended = self.store.expire_events(self.start + timedelta(seconds=21))

        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertEqual(first["event_id"], second["event_id"])
        self.assertEqual(first["state"], "confirmed")
        self.assertEqual(first["revision"], 1)
        self.assertEqual(second["state"], "active")
        self.assertEqual(second["revision"], 2)
        self.assertEqual(len(ended), 1)
        self.assertEqual(ended[0]["state"], "ended")
        self.assertEqual(ended[0]["revision"], 3)

        events = self.rows("events")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["clip_count"], 2)
        self.assertEqual(events[0]["maximum_detector_score"], 0.95)
        self.assertEqual(events[0]["state"], "ended")
        self.assertEqual(len(self.rows("event_transitions")), 3)
        self.assertEqual(len(self.rows("mqtt_outbox")), 7)

    def test_confirmed_payload_preserves_informational_classification(self) -> None:
        transition = self.store.handle_inference(inference(self.start, cry=True))

        self.assertTrue(transition["cry_type"]["informational"])
        self.assertTrue(transition["cry_type"]["accepted"])
        self.assertEqual(transition["cry_type"]["label"], "tired")
        messages = self.rows("mqtt_outbox")
        event_message = next(row for row in messages if row["retain"] == 0)
        payload = json.loads(event_message["payload_json"])
        self.assertEqual(payload["event_id"], transition["event_id"])
        self.assertEqual(payload["detector"]["threshold"], 0.182690)

    def test_notification_acknowledgment_is_durable_and_idempotent(self) -> None:
        transition = self.store.handle_inference(inference(self.start, cry=True))
        event_id = transition["event_id"]
        acknowledgement = {"schema_version": 1, "event_id": event_id, "status": "delivered"}

        self.assertTrue(
            self.store.acknowledge_notification(event_id, acknowledgement)
        )
        self.assertFalse(
            self.store.acknowledge_notification(event_id, acknowledgement)
        )
        self.assertEqual(len(self.rows("notification_deliveries")), 1)
        messages = self.rows("mqtt_outbox")
        tombstones = [row for row in messages if row["payload_json"] == ""]
        self.assertEqual(len(tombstones), 2)
        self.assertTrue(all(row["retain"] == 1 for row in tombstones))

    def test_confirmation_after_gap_creates_a_new_event(self) -> None:
        first = self.store.handle_inference(inference(self.start, cry=True))
        second = self.store.handle_inference(
            inference(self.start + timedelta(seconds=16), cry=True)
        )

        self.assertNotEqual(first["event_id"], second["event_id"])
        self.assertEqual(len(self.rows("events")), 2)
        states = sorted(row["state"] for row in self.rows("events"))
        self.assertEqual(states, ["confirmed", "ended"])

    def test_acknowledgement_persists_only_delivery_fields(self) -> None:
        event_id = self.store.handle_inference(inference(self.start, cry=True))["event_id"]
        self.store.acknowledge_notification(event_id, {
            "schema_version": 1, "event_id": event_id, "status": "delivered",
            "audio": "do-not-store-this",
        })
        acknowledgement = json.loads(self.rows("notification_deliveries")[0]["acknowledgement_json"])
        self.assertEqual(acknowledgement, {
            "schema_version": 1, "event_id": event_id, "status": "delivered",
        })

    def test_invalid_ack_does_not_clear_pending_notification(self) -> None:
        event_id = self.store.handle_inference(inference(self.start, cry=True))["event_id"]
        messages_before = len(self.rows("mqtt_outbox"))
        for fields in ({"schema_version": 2, "status": "delivered"},
                       {"schema_version": 1, "status": "failed"},
                       {"schema_version": 1, "status": "delivered", "event_id": "different-event"},
                       {"status": "delivered"}):
            self.assertFalse(self.store.acknowledge_notification(event_id, {"event_id": event_id, **fields}))
        self.assertEqual(self.rows("notification_deliveries"), [])
        self.assertEqual(len(self.rows("mqtt_outbox")), messages_before)

    def test_clip_identity_is_deduplicated_across_restart_and_episode_gap(self) -> None:
        record = {**inference(self.start, cry=True), "clip_id": "clip-synthetic-upload"}
        self.store.handle_inference(record)
        self.store.close()
        self.store = EventStore(self.database, episode_gap_seconds=15.0)
        # Startup may expire the historical episode. A retry must not create another.
        messages_before = len(self.rows("mqtt_outbox"))
        record["received_at_utc"] = (self.start + timedelta(seconds=30)).isoformat()
        self.assertIsNone(self.store.handle_inference(record))
        self.assertTrue(self.store.has_clip(record["clip_id"]))
        self.assertEqual(len(self.rows("clips")), 1)
        self.assertEqual(len(self.rows("events")), 1)
        self.assertEqual(len(self.rows("mqtt_outbox")), messages_before)

    def test_follow_up_classification_never_replaces_initial_type(self) -> None:
        self.store.handle_inference(inference(self.start, cry=True))
        follow_up = inference(self.start + timedelta(seconds=5), cry=True)
        follow_up["cry_type_classifier"] = {
            "label": "hungry",
            "candidate_label": "hungry",
            "confidence": 0.95,
            "accepted": True,
        }

        transition = self.store.handle_inference(follow_up)

        event = self.rows("events")[0]
        self.assertEqual(event["probable_type"], "tired")
        self.assertEqual(event["type_confidence"], 0.81)
        self.assertEqual(event["type_accepted"], 1)
        self.assertEqual(transition["cry_type"]["label"], "tired")
        self.assertEqual(transition["cry_type"]["candidate_label"], "tired")

    def test_initial_abstention_is_immutable_for_the_episode(self) -> None:
        first = inference(self.start, cry=True)
        first["cry_type_classifier"] = {
            "label": "unknown",
            "candidate_label": "tired",
            "confidence": 0.30,
            "accepted": False,
        }
        self.store.handle_inference(first)

        follow_up = inference(self.start + timedelta(seconds=5), cry=True)
        follow_up["cry_type_classifier"] = {
            "label": "hungry",
            "candidate_label": "hungry",
            "confidence": 0.99,
            "accepted": True,
        }
        transition = self.store.handle_inference(follow_up)

        event = self.rows("events")[0]
        self.assertEqual(event["probable_type"], "unknown")
        self.assertEqual(event["type_confidence"], 0.30)
        self.assertEqual(event["type_accepted"], 0)
        self.assertEqual(transition["cry_type"]["label"], "unknown")
        self.assertEqual(transition["cry_type"]["candidate_label"], "tired")

    def test_type_classification_is_needed_only_for_first_clip(self) -> None:
        self.assertTrue(self.store.needs_initial_type_classification(self.start))
        self.store.handle_inference(inference(self.start, cry=True))

        self.assertFalse(
            self.store.needs_initial_type_classification(
                self.start + timedelta(seconds=14)
            )
        )
        self.assertTrue(
            self.store.needs_initial_type_classification(
                self.start + timedelta(seconds=15)
            )
        )


if __name__ == "__main__":
    unittest.main()
