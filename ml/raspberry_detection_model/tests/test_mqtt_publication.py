from __future__ import annotations

import sys
import sqlite3
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

RUNTIME = Path(__file__).resolve().parents[1] / "raspberry_pi"
sys.path.insert(0, str(RUNTIME))

from cry_event_service import EventStore, MqttOutboxWorker  # noqa: E402
from test_cry_event_service import inference  # noqa: E402


class PublicationTest(unittest.TestCase):
    def run_publication(self, *, acknowledged: bool = True):
        message = {
            "outbox_id": 7, "event_id": "cry-test", "attempts": 0,
            "topic": "nursery/v1/notifications/pending/cry-test",
            "payload_json": '{"event_id":"cry-test"}', "qos": 1, "retain": 1,
        }
        store = Mock()
        store.expire_events.return_value = []
        store.pending_messages.side_effect = [[message], []]
        info = Mock()
        info.is_published.return_value = acknowledged
        worker = MqttOutboxWorker.__new__(MqttOutboxWorker)
        worker.store = store
        worker.client = Mock()
        worker.client.publish.return_value = info
        worker._stop = threading.Event()
        worker._connected = SimpleNamespace(is_set=lambda: True)
        worker._drain_pending()
        worker.client.publish.assert_called_once_with(
            message["topic"], message["payload_json"], qos=1, retain=True,
        )
        return store

    def test_broker_ack_marks_outbox_published(self):
        store = self.run_publication()
        store.mark_published.assert_called_once_with(7)
        store.mark_failed.assert_not_called()

    def test_missing_broker_ack_keeps_outbox_pending(self):
        with self.assertLogs("cry_event_service", level="WARNING"):
            store = self.run_publication(acknowledged=False)
        store.mark_published.assert_not_called()
        store.mark_failed.assert_called_once()


class ImmediatePublicationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name) / "events.sqlite3"
        self.store = EventStore(self.path)
        self.worker = MqttOutboxWorker.__new__(MqttOutboxWorker)
        self.worker.store = self.store
        self.worker._stop = threading.Event()
        self.worker._connected = threading.Event()
        self.worker._connected.set()
        self.worker.client = Mock()
        info = Mock()
        info.is_published.return_value = True
        self.worker.client.publish.return_value = info
        self.thread = None

    def tearDown(self):
        self.worker._stop.set()
        self.store.outbox_ready.set()
        if self.thread:
            self.thread.join(timeout=2)
            self.assertFalse(self.thread.is_alive())
        self.store.close()
        self.temporary.cleanup()

    def queue_clip(self):
        return self.store.handle_inference(inference(datetime.now(timezone.utc), cry=True))

    def start_worker(self):
        self.thread = threading.Thread(target=self.worker._run)
        self.store.outbox_ready.set()
        self.thread.start()

    def test_commit_wakes_idle_worker_and_is_visible_before_publication(self):
        idle = threading.Event()
        notified = threading.Event()
        durable_counts = []
        original_pending = self.store.pending_messages

        def pending():
            rows = original_pending()
            if not rows:
                idle.set()
            return rows

        def publish(topic, payload, **options):
            with sqlite3.connect(self.path) as connection:
                durable_counts.append(connection.execute("SELECT COUNT(*) FROM mqtt_outbox").fetchone()[0])
            if "/notifications/pending/" in topic:
                notified.set()
            info = Mock()
            info.is_published.return_value = True
            return info

        with patch.object(self.store, "pending_messages", side_effect=pending):
            self.worker.client.publish.side_effect = publish
            self.start_worker()
            self.assertTrue(idle.wait(0.5))
            self.queue_clip()
            self.assertTrue(notified.wait(0.5), "Publication waited for the old one-second polling interval")
        self.assertTrue(durable_counts)
        self.assertTrue(all(count >= 3 for count in durable_counts))

    def test_rollback_never_signals_or_exposes_partial_event(self):
        original_queue = self.store._queue_raw_locked

        def fail_after_insert(*args, **kwargs):
            original_queue(*args, **kwargs)
            raise RuntimeError("injected transaction failure")

        with patch.object(self.store, "_queue_raw_locked", side_effect=fail_after_insert):
            with self.assertRaises(RuntimeError):
                self.queue_clip()
        self.assertFalse(self.store.outbox_ready.is_set())
        self.assertEqual(self.store.pending_messages(), [])
        self.queue_clip()
        self.assertTrue(self.store.outbox_ready.is_set())

    def test_acknowledgment_queues_durable_clear_and_wakes_worker(self):
        event = self.queue_clip()
        self.store.outbox_ready.clear()
        self.assertTrue(self.store.acknowledge_notification(event["event_id"], {
            "schema_version": 1, "event_id": event["event_id"], "status": "delivered",
        }))
        self.assertTrue(self.store.outbox_ready.is_set())
        self.assertEqual(len(self.store.pending_messages()), 5)
        self.store.outbox_ready.clear()
        self.assertFalse(self.store.acknowledge_notification(event["event_id"], {
            "schema_version": 1, "event_id": event["event_id"], "status": "delivered",
        }))
        self.assertFalse(self.store.outbox_ready.is_set())

    def test_commit_during_drain_is_not_lost_and_batches_have_no_polling_gap(self):
        self.queue_clip()
        inserted = False

        def publish(topic, payload, **options):
            nonlocal inserted
            if not inserted:
                inserted = True
                for _ in range(12):
                    self.queue_clip()
            info = Mock()
            info.is_published.return_value = True
            return info

        self.worker.client.publish.side_effect = publish
        self.assertTrue(self.worker._drain_pending())
        self.assertEqual(self.store.pending_messages(), [])
        self.assertEqual(self.worker.client.publish.call_count, 27)

    def test_restart_preserves_pending_messages_and_reconnect_wakes_drain(self):
        self.queue_clip()
        self.store.close()
        self.store = EventStore(self.path)
        self.worker.store = self.store
        self.assertEqual(len(self.store.pending_messages()), 3)
        self.worker.processing_node = "test"
        self.worker.host = "broker"
        self.worker.port = 1883
        self.worker._connected.clear()
        self.worker._on_connect(self.worker.client, None, None, 0, None)
        self.assertTrue(self.store.outbox_ready.is_set())
        self.assertTrue(self.worker._drain_pending())
        self.assertEqual(self.store.pending_messages(), [])


if __name__ == "__main__":
    unittest.main()
