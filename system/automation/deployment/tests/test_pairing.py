import importlib.util
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "cry_monitor_init",
    DEPLOYMENT_DIR / "docker" / "init" / "init.py",
)
assert SPEC is not None and SPEC.loader is not None
INIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INIT)


class PairingGoldenVectorTest(unittest.TestCase):
    def test_disabled_memory_controller_blocks_startup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            controllers = Path(directory) / "controllers"
            controllers.write_text("cpu io pids\n")
            with patch.object(INIT.sys, "argv", ["init", "ensure"]), patch.object(
                INIT, "Path", return_value=controllers
            ), patch.object(INIT, "ensure") as ensure:
                with self.assertRaisesRegex(SystemExit, "Memory cgroup"):
                    INIT.main()
                ensure.assert_not_called()
                controllers.write_text("cpu io memory pids\n")
                self.assertEqual(INIT.main(), 0)
                ensure.assert_called_once()

    def test_existing_credentials_are_preserved_and_not_logged(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            secrets_dir = root / "secrets"
            secrets_dir.mkdir()
            vector = json.loads(
                (DEPLOYMENT_DIR / "pairing-golden-vector.json").read_text()
            )
            originals = {
                "receiver-id": "synthetic-id\n",
                "pairing.code": vector["formatted_code"] + "\n",
                "clients.psk": vector["identity"] + ":" + vector["psk_hex"] + "\n",
                "receiver-mqtt.username": "cry_publisher\n",
                "receiver-mqtt.password": "synthetic-receiver-password\n",
                "homeassistant-mqtt.username": "homeassistant\n",
                "homeassistant-mqtt.password": "synthetic-ha-password\n",
                "mosquitto.passwd": "synthetic-hashed-passwords\n",
            }
            for name, content in originals.items():
                (secrets_dir / name).write_text(content)
            output = io.StringIO()
            with (
                patch.object(INIT, "SECRET_DIR", secrets_dir),
                patch.object(INIT, "CRY_DATA_DIR", root / "cry"),
                patch.object(INIT, "MOSQUITTO_DATA_DIR", root / "mqtt"),
                patch.object(INIT.os, "chown"),
                contextlib.redirect_stdout(output),
            ):
                INIT.ensure()
                INIT.ensure()
                (secrets_dir / "receiver-id").unlink()
                with self.assertRaises(RuntimeError):
                    INIT.ensure()
                (secrets_dir / "receiver-id").write_text(originals["receiver-id"])
            for name, content in originals.items():
                self.assertEqual((secrets_dir / name).read_text(), content)
            for service, required in {
                "gateway": {"clients.psk"},
                "receiver": {"receiver-mqtt.username", "receiver-mqtt.password"},
                "broker": {"mosquitto.passwd"},
                "discovery": {"receiver-id"},
            }.items():
                self.assertEqual(
                    {p.name for p in (secrets_dir / service).iterdir()}, required
                )
            self.assertNotIn(vector["formatted_code"], output.getvalue())
            self.assertNotIn("synthetic-ha-password", output.getvalue())
            self.assertNotIn("synthetic-receiver-password", output.getvalue())

    def test_incomplete_state_does_not_replace_existing_credentials(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(INIT, "SECRET_DIR", Path(directory)),
        ):
            psk = Path(directory) / "clients.psk"
            psk.write_text("synthetic-existing-psk")
            with self.assertRaises(RuntimeError):
                INIT.ensure_pairing()
            self.assertEqual(psk.read_text(), "synthetic-existing-psk")
            password = Path(directory) / "homeassistant-mqtt.password"
            password.write_text("synthetic-existing-password")
            with self.assertRaises(RuntimeError):
                INIT.ensure_mqtt_credentials()
            self.assertEqual(password.read_text(), "synthetic-existing-password")

    def test_code_hkdf_and_identity(self) -> None:
        vector = json.loads(
            (DEPLOYMENT_DIR / "pairing-golden-vector.json").read_text(encoding="utf-8")
        )
        raw = bytes.fromhex(vector["raw_hex"])
        code = INIT.crockford_encode(raw)
        identity, psk = INIT.derive_pairing(raw)

        self.assertEqual(code, vector["formatted_code"])
        self.assertEqual(code.replace("-", ""), vector["normalized_code"])
        self.assertEqual(INIT.crockford_decode(code), raw)
        self.assertEqual(psk.hex(), vector["psk_hex"])
        self.assertEqual(identity, vector["identity"])


if __name__ == "__main__":
    unittest.main()
