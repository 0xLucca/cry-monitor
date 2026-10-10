from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

RUNTIME = Path(__file__).resolve().parents[1] / "raspberry_pi"
sys.path.insert(0, str(RUNTIME))

from cry_event_service import MqttOutboxWorker  # noqa: E402


class PublicationTest(unittest.TestCase):
    def run_publication(self, *, acknowledged: bool = True):
        message = {
            "outbox_id": 7, "event_id": "cry-test", "attempts": 0,
            "topic": "nursery/v1/notifications/pending/cry-test",
            "payload_json": '{"event_id":"cry-test"}', "qos": 1, "retain": 1,
        }
        store = Mock()
        store.expire_events.return_value = []
        store.pending_messages.return_value = [message]
        info = Mock()
        info.is_published.return_value = acknowledged
        worker = MqttOutboxWorker.__new__(MqttOutboxWorker)
        worker.store = store
        worker.client = Mock()
        worker.client.publish.return_value = info
        worker._stop = Mock()
        worker._stop.wait.side_effect = [False, True]
        worker._connected = SimpleNamespace(is_set=lambda: True)
        worker._run()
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


if __name__ == "__main__":
    unittest.main()
