import importlib.util
import json
import unittest
from pathlib import Path


DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "cry_monitor_init",
    DEPLOYMENT_DIR / "docker" / "init" / "init.py",
)
assert SPEC is not None and SPEC.loader is not None
INIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INIT)


class PairingGoldenVectorTest(unittest.TestCase):
    def test_code_hkdf_and_identity(self) -> None:
        vector = json.loads((DEPLOYMENT_DIR / "pairing-golden-vector.json").read_text(encoding="utf-8"))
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
