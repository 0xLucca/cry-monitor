from __future__ import annotations

import os
import socket
import struct
import sys
import tempfile
import unittest
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[1] / "raspberry_pi"
sys.path.insert(0, str(RUNTIME))

from cry_event_service import mqtt_credentials_from_environment  # noqa: E402
from receiver_protocol import CLIP_RECEIVED_RESPONSE, receive_clip  # noqa: E402


class ReceiverProtocolTest(unittest.TestCase):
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
