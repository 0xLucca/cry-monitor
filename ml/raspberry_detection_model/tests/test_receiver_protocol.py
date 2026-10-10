from __future__ import annotations

import os
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[1] / "raspberry_pi"
sys.path.insert(0, str(RUNTIME))

from cry_event_service import mqtt_credentials_from_environment  # noqa: E402
from receiver_protocol import CLIP_RECEIVED_RESPONSE, receive_clip, receive_exact  # noqa: E402


class ReceiverProtocolTest(unittest.TestCase):
    def test_trickling_connection_cannot_extend_total_deadline(self) -> None:
        sender, receiver = socket.socketpair()
        receiver.settimeout(1)
        def send_slowly():
            try:
                for _ in range(20):
                    sender.sendall(b"x")
                    time.sleep(0.025)
            except OSError:
                pass
        thread = threading.Thread(target=send_slowly)
        thread.start()
        try:
            with self.assertRaises(TimeoutError):
                receive_exact(receiver, 100, time.monotonic() + 0.1)
            self.assertEqual(receiver.gettimeout(), 1)
        finally:
            receiver.close()
            thread.join(timeout=2)
            sender.close()
        self.assertFalse(thread.is_alive())

    def test_pcm2_rejects_bad_metadata_before_reading_audio(self) -> None:
        for pre_trigger, score, threshold in ((5, 0.8, 0.5), (0, float("nan"), 0.5),
                                               (0, 0.8, float("inf")), (0, -0.1, 0.5)):
            sender, receiver = socket.socketpair()
            try:
                sender.sendall(struct.pack("<4sIHHIIffII", b"PCM2", 16000, 1, 16, 4,
                                           pre_trigger, score, threshold, 1, 1))
                with self.assertRaises(RuntimeError):
                    receive_clip(receiver)
            finally:
                sender.close()
                receiver.close()

    def test_clip_acknowledgement_has_fixed_wire_value(self) -> None:
        self.assertEqual(CLIP_RECEIVED_RESPONSE, b"CMO2")

    def test_pcm1_accepts_a_pre_read_magic(self) -> None:
        sender, receiver = socket.socketpair()
        try:
            payload = struct.pack("<4h", 1, -2, 3, -4)
            sender.sendall(struct.pack("<IHHI", 16_000, 1, 16, 4) + payload)
            metadata, received = receive_clip(receiver, b"PCM1")
        finally:
            sender.close()
            receiver.close()

        self.assertEqual(received, payload)
        self.assertEqual(metadata["protocol"], "PCM1")
        self.assertEqual(metadata["sample_count"], 4)

    def test_mqtt_credentials_can_be_loaded_from_files(self) -> None:
        names = (
            "CRY_MQTT_USERNAME",
            "CRY_MQTT_PASSWORD",
            "CRY_MQTT_USERNAME_FILE",
            "CRY_MQTT_PASSWORD_FILE",
        )
        previous = {name: os.environ.get(name) for name in names}
        try:
            with tempfile.TemporaryDirectory() as temporary:
                username = Path(temporary) / "username"
                password = Path(temporary) / "password"
                username.write_text("receiver\n", encoding="utf-8")
                password.write_text("secret\n", encoding="utf-8")
                os.environ.pop("CRY_MQTT_USERNAME", None)
                os.environ.pop("CRY_MQTT_PASSWORD", None)
                os.environ["CRY_MQTT_USERNAME_FILE"] = str(username)
                os.environ["CRY_MQTT_PASSWORD_FILE"] = str(password)
                self.assertEqual(
                    mqtt_credentials_from_environment(),
                    ("receiver", "secret"),
                )
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


if __name__ == "__main__":
    unittest.main()
