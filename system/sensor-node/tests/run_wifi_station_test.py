"""Compile the production Wi-Fi station with host SDK doubles and sanitizers."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as temporary:
    includes = Path(temporary)
    for name in ("esp_err.h", "esp_attr.h", "esp_check.h", "esp_log.h",
                 "esp_random.h", "esp_mac.h", "esp_event.h", "esp_netif.h",
                 "esp_wifi.h", "freertos/FreeRTOS.h", "freertos/event_groups.h",
                 "freertos/semphr.h"):
        header = includes / name
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text("/* Declarations supplied by wifi_station_test.h. */\n")
    executable = includes / "wifi-station-test"
    subprocess.run([
        "cc", "-std=c11", "-D_POSIX_C_SOURCE=200809L", "-O2",
        "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined",
        "-I", str(includes), "-I", str(root / "src"),
        "-include", str(root / "tests/wifi_station_test.h"),
        str(root / "src/modules/wifi_station/wifi_station.c"),
        str(root / "tests/wifi_station_test.c"), "-o", str(executable),
    ], check=True)
    for scenario in ("deep-sleep", "fallback", "fallback-errors", "changed-network",
                     "maximum-ssid", "stop", "invalid-input", "unsuccessful-ap",
                     "fixed-setup-password"):
        subprocess.run([str(executable), scenario], check=True)
