"""Compile production firmware pairing functions against host SDK doubles."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as temporary:
    includes = Path(temporary)
    for name in ("esp_err.h", "esp_check.h", "esp_log.h", "esp_random.h", "nvs.h",
                 "psa/crypto.h", "esp_heap_caps.h", "esp_tls.h", "esp_tls_errors.h",
                 "freertos/FreeRTOS.h", "freertos/task.h", "lwip/inet.h",
                 "mbedtls/ssl.h", "mbedtls/ssl_ciphersuites.h", "mdns.h"):
        header = includes / name
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text("/* Declarations supplied by receiver_pairing_test.h. */\n")
    executable = includes / "pairing-test"
    subprocess.run([
        "cc", "-std=c11", "-O2", "-I", str(includes), "-I", str(root / "src"),
        "-include", str(root / "tests/receiver_pairing_test.h"),
        str(root / "src/modules/receiver_credentials/receiver_credentials.c"),
        str(root / "src/modules/receiver_connection/receiver_connection.c"),
        str(root / "tests/receiver_pairing_test.c"), "-o", str(executable),
    ], check=True)
    subprocess.run([str(executable)], check=True)
