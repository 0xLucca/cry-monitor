"""Compile production firmware pairing functions against host SDK doubles."""
from pathlib import Path
import importlib.util
import socket
import subprocess
import tempfile
import threading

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
    fixture = includes / "pcm2.bin"
    subprocess.run([str(executable), str(fixture)], check=True)
    spec = importlib.util.spec_from_file_location(
        "receiver_protocol", root.parents[1] / "ml/raspberry_detection_model/raspberry_pi/receiver_protocol.py")
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    frame = fixture.read_bytes()
    sender, receiver = socket.socketpair()
    receiver.settimeout(2)
    def transmit():
        try:
            for offset in range(0, len(frame), 137):
                sender.sendall(frame[offset:offset + 137])
        finally:
            sender.close()
    thread = threading.Thread(target=transmit)
    thread.start()
    try:
        metadata, received = protocol.receive_clip(receiver)
        assert received == frame[36:]
        assert metadata["sample_count"] == 80000
        assert metadata["pre_trigger_samples"] == 20224
        assert metadata["sequence"] == 17
        assert metadata["duration_seconds"] == 5.0
    finally:
        receiver.close()
        thread.join(timeout=2)
    assert not thread.is_alive()
    print("Cross-language PCM2: production C upload parsed by production Python receiver; all 160000 PCM bytes match")
