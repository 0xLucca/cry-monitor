# Firmware and audio experiments

Choose the prototype for the part of the system you want to test. Each guide explains the hardware or inputs it needs and what to look for when it runs.

| Prototype | What it tests |
| --- | --- |
| [Audio monitor](audio-monitor/README.md) | Read live microphone level and frequency. |
| [Sound trigger monitor](sound-trigger-monitor/README.md) | Check the sound comparator and adjust its threshold. |
| [Sound trigger deep sleep](sound-trigger-deep-sleep/README.md) | Wake the ESP32-S3 with the sound comparator. |
| [Wi-Fi connection](wifi-connect-test/README.md) | Check Wi-Fi association and address assignment. |
| [One-shot Wi-Fi capture](audio-wifi-capture/README.md) | Record a short microphone clip and save it as a WAV on another computer. |
| [Dataset rerecording](audio-dataset-rerecord/README.md) | Replay labeled WAVs and capture them through the ESP32 microphone. |
| [Audio input conditioning](audio-input-conditioning/README.md) | Process and compare recorded WAVs on the host. |
| [Audio filter experiment](audio-filter-experiment/README.md) | Compare raw and filtered audio on the ESP32. |
| [Cry trigger frontend](audio-ml-trigger/README.md) | Compare the ESP32 log-mel features with a Python reference. |
| [V1 serial inference](audio-ml-inference-serial/README.md) | Compare V1 trigger model scores on the host and ESP32. |
| [V3 serial inference](audio-ml-v3-inference-serial/README.md) | Check the V3 model with the same int8 input on both devices. |
| [DSP cascade trigger](audio-dsp-cascade-trigger-wifi/README.md) | Detect candidate cries with audio filters and verify the uploaded clips. |
| [V1 live ML trigger](audio-ml-live-trigger-wifi/README.md) | Run the early ML trigger from the microphone and send candidate clips. |
| [V3 live ML trigger](audio-ml-v3-live-trigger-wifi/README.md) | Run continuous V3 inference and upload candidate clips over TLS. |
| [V3 low-power trigger](audio-ml-v3-low-power-trigger-wifi/README.md) | Wake on sound, run V3 inference, and return to sleep. |
| [INA219 power monitor](ina219-power-monitor/README.md) | Record power measurements for the two V3 modes. |
| [Secure connectivity](secure-connectivity-test/README.md) | Check sensor enrollment, receiver discovery, and a TLS ping. |
| [Setup portal policy](security-setup-test/README.md) | Observe whether the setup portal shuts down when its time window expires. |

## Prepare to build

Create and activate the PlatformIO environment using the [tool installation steps](../README.md#build-the-production-firmware). Run prototype firmware commands from `system/sensor-node`. The S3 examples use an ESP32-S3 with 16 MB flash and octal PSRAM. The INA219 instrument uses an ESP32-WROOM-32.

## Choose the serial port

Connect the board with a USB data cable. Use its UART connector if it has two USB ports. Run `pio device list` to identify the port and set `ESP_PORT` to it in the same terminal. Replace `/dev/ttyUSB0` with the port for your board.

```sh
pio device list
ESP_PORT=/dev/ttyUSB0
```

## Upload an ESP32-S3 prototype

Close any serial monitor and use the upload command in the project guide. When the uploader prompts you, hold **BOOT**, tap **EN/RESET**, then release **BOOT** promptly. Wait for `Application verified` before opening the monitor. The uploader checks the flash layout and preserves the board's saved settings.

Use the project's monitor command at 115200 baud with `--rts 0 --dtr 0`. Tap **EN/RESET** with **BOOT** released if you need to see the startup messages again. Press Ctrl+C to close the monitor before opening the port in another tool.

### Serial runners

The dataset rerecording and serial inference runners toggle RTS and DTR on their adapter. For these runners, use a 3.3 V USB-to-UART adapter with TX connected to the board's UART RX, RX connected to UART TX, and a shared ground. Leave the adapter's boot and reset controls disconnected. Set `ESP_PORT` to the adapter's port and close the monitor before starting the runner. When the runner is waiting for the firmware's ready message, tap **EN/RESET** with **BOOT** released.

## Build with local Wi-Fi settings

The project guides identify which of these build values to supply. Create a temporary header outside the repository and open it in an editor.

```sh
lab_config=$(mktemp /tmp/cry-monitor-lab.XXXXXX)
nano "$lab_config"
```

Paste the definitions your prototype uses. Replace the example Wi-Fi values with your exact 2.4 GHz network name and password. The lab builds accept up to 31 bytes for the name and 63 bytes for the password. Keep the double quotes and escape any quotes or backslashes inside the values as `\"` or `\\`.

```c
#define SENSOR_NODE_LAB_WIFI_SSID "YOUR_WIFI_SSID"
#define SENSOR_NODE_LAB_WIFI_PASSWORD "YOUR_WIFI_PASSWORD"
#define SENSOR_NODE_LAB_RECEIVER_HOST "RECEIVER_LAN_IP"
#define SERVER_HOST "CAPTURE_HOST_LAN_IP"
```

For an address value, use the LAN IPv4 address of the computer running the project's listener. On Linux, `ip -br -4 address` lists its interfaces and addresses. The lab audio listeners use plain TCP on port 3333 by default.

Run the build command from the project guide in the same terminal. After building, remove the temporary header with `rm "$lab_config"`. Keep the firmware build output private because it contains the credentials.
