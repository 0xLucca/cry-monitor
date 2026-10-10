import importlib.util
import contextlib
import io
import json
import tempfile
import unittest
import sys
import concurrent.futures
from pathlib import Path
from unittest.mock import patch


DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOYMENT_DIR / "docker" / "init"))
SPEC = importlib.util.spec_from_file_location(
    "cry_monitor_init",
    DEPLOYMENT_DIR / "docker" / "init" / "init.py",
)
assert SPEC is not None and SPEC.loader is not None
INIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INIT)
PAIRING = INIT.pairing


class OneUsePairingTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        PAIRING.save(self.directory, {"version": 1, "bootstrap": None, "clients": {}})
        self.code = PAIRING.new_code(self.directory, reload=False)
        self.bootstrap = PAIRING.load(self.directory)["bootstrap"]
        self.key = bytes(range(32))
        self.identity = "esp32-0123456789abcdef"

    def request(self, identity=None, key=None, proof=None):
        return (proof or bytes.fromhex(self.bootstrap["psk"])) + \
            (identity or self.identity).encode().ljust(24, b"\0") + (key or self.key)

    def test_code_matches_esp_derivation(self):
        identity, key = INIT.derive_pairing(INIT.crockford_decode(self.code))
        self.assertEqual(identity, self.bootstrap["identity"])
        self.assertEqual(key.hex(), self.bootstrap["psk"])

    def test_consumption_and_independent_key_survive_restart(self):
        PAIRING.enroll(self.directory, self.request(), reload=False)
        state = PAIRING.load(self.directory)
        self.assertIsNone(state["bootstrap"])
        self.assertEqual(state["clients"], {self.identity: self.key.hex()})
        PAIRING.sync(self.directory, state)
        with self.assertRaises(ValueError):
            PAIRING.enroll(self.directory, self.request(), reload=False)
        self.assertNotIn(self.bootstrap["psk"], (self.directory / "pairing.psk").read_text())

    def test_refresh_invalidates_previous_code_and_keeps_clients(self):
        PAIRING.enroll(self.directory, self.request(), reload=False)
        PAIRING.new_code(self.directory, reload=False)
        state = PAIRING.load(self.directory)
        self.assertEqual(state["clients"][self.identity], self.key.hex())
        with self.assertRaises(ValueError):
            PAIRING.enroll(self.directory, self.request("esp32-fedcba9876543210"), reload=False)

    def test_refresh_rejects_stale_authenticated_session(self):
        request = self.request()
        PAIRING.new_code(self.directory, reload=False)
        with self.assertRaises(ValueError):
            PAIRING.enroll(self.directory, request, reload=False)
        self.assertEqual(PAIRING.load(self.directory)["clients"], {})

    def test_another_device_cannot_reuse_an_existing_key(self):
        PAIRING.enroll(self.directory, self.request(), reload=False)
        PAIRING.new_code(self.directory, reload=False)
        proof = bytes.fromhex(PAIRING.load(self.directory)["bootstrap"]["psk"])
        with self.assertRaises(ValueError):
            PAIRING.enroll(self.directory, self.request("esp32-fedcba9876543210", proof=proof), reload=False)

    def test_wrong_proof_or_reused_key_does_not_consume_code(self):
        for request in (self.request(proof=bytes(32)), self.request(key=bytes.fromhex(self.bootstrap["psk"])), b"bad"):
            with self.assertRaises(ValueError):
                PAIRING.enroll(self.directory, request, reload=False)
            self.assertEqual(PAIRING.load(self.directory)["bootstrap"], self.bootstrap)

    def test_crash_after_commit_repairs_tables_without_reactivating_code(self):
        with patch.object(PAIRING, "sync", side_effect=OSError("simulated power loss")):
            with self.assertRaises(OSError):
                PAIRING.enroll(self.directory, self.request(), reload=False)
        state = PAIRING.load(self.directory)
        self.assertIsNone(state["bootstrap"])
        PAIRING.sync(self.directory, state)
        self.assertIn(self.key.hex(), (self.directory / "clients.psk").read_text())
        self.assertNotIn(self.bootstrap["psk"], (self.directory / "pairing.psk").read_text())

    def test_concurrent_requests_only_enroll_one_device(self):
        def attempt(index):
            try:
                PAIRING.enroll(self.directory, self.request(f"esp32-{index:016x}"), reload=False)
                return True
            except ValueError:
                return False
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sum(pool.map(attempt, range(2))), 1)
        self.assertEqual(len(PAIRING.load(self.directory)["clients"]), 1)

    def test_initializer_does_not_recreate_consumed_code(self):
        root = self.directory / "installation"
        root.mkdir()
        with patch.object(INIT, "SECRET_DIR", root), patch.object(INIT.os, "chown"):
            INIT.create_pairing()
            gateway = root / "gateway"
            proof = bytes.fromhex(PAIRING.load(gateway)["bootstrap"]["psk"])
            PAIRING.enroll(gateway, self.request(proof=proof), reload=False)
            before = PAIRING.load(gateway)
            INIT.ensure_pairing()
            self.assertEqual(PAIRING.load(gateway), before)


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
                "gateway": {"clients.psk", "pairing.psk", "pairing.json", ".pairing.lock"},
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
