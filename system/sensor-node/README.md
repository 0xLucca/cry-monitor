# ESP32-S3 sensor

## Wire the hardware

Use an ESP32-S3 board with 16 MB flash and octal PSRAM, such as an ESP32-S3-DevKitC-1 with an N16R8 module. The production firmware also uses a 3.3 V I²S microphone and an active-low sound comparator to wake from deep sleep. Disconnect power while wiring and connect both modules to the ESP32 ground.

| Module pin | ESP32-S3 |
| --- | --- |
| Microphone SCK / BCLK | GPIO4 |
| Microphone WS / LRCLK | GPIO5 |
| Microphone SD / DOUT | GPIO6 |
| Microphone L/R on the reference hardware | 3.3 V |
| Comparator D0 / digital out | GPIO8 |
| Microphone and comparator VCC | 3.3 V |
| Microphone and comparator GND | GND |

For the reference audio module, use the microphone pins marked SCK, WS and SD. The speaker amplifier connections on that module are unused. Adjust the comparator so D0 is high in a quiet room and goes low when sound crosses its threshold.

## Build the production firmware

Run these commands from the repository root on the computer you will use to flash the ESP32. On Ubuntu, install Python first with `sudo apt install -y python3 python3-venv`.

```sh
cd system/sensor-node
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'platformio==6.2.0' 'esptool==4.11.0'
pio run
```

The first build downloads the toolchain and prints `SUCCESS` when the firmware is ready.

## Flash and verify

1. Plug the board into the computer with a USB data cable. Use the UART connector if the board has two USB ports. Run `pio device list` to find the board's port, such as `/dev/ttyUSB0` on Linux.
2. Close any serial monitor. Run the uploader from `system/sensor-node` with your board's port.

   ```sh
   python scripts/flash_sensor.py --port /dev/ttyUSB0 --wait-for-download 60
   ```

3. When prompted, hold **BOOT**, tap **EN/RESET**, then release **BOOT** promptly. Wait for `Application verified`. The uploader restarts the board.

To check the startup log, open the monitor on the same port with both control lines inactive.

```sh
pio device monitor --port /dev/ttyUSB0 --baud 115200 --rts 0 --dtr 0
```

If the sensor remains in download mode after a verified upload, tap **EN/RESET** with **BOOT** released. Quit the monitor with Ctrl+C before another upload.

If Ubuntu denies access to the serial port, check its group with `ls -l /dev/ttyUSB0` using your port. If the group is `dialout`, run `sudo usermod -aG dialout "$USER"`, then sign out and back in. [PlatformIO serial permissions](https://docs.platformio.org/en/latest/core/installation/udev-rules.html#alternative-using-group-membership).

## Enroll the sensor

Start the [receiver](../automation/deployment/README.md#start-the-stack) before enrolling. The ESP32 needs 2.4 GHz Wi-Fi on the same local network as the receiver.

### Get a one-use pairing code

On the Linux computer, read the code from `system/automation/deployment`.

```sh
sudo cat ./data/secrets/gateway/pairing.code
```

The code pairs the sensor with the receiver. Pairing and audio uploads use TLS automatically.

### Choose Wi-Fi in the captive portal

1. Power on the unconfigured ESP32. On your phone or computer, open Wi-Fi settings, select **SensorNode-Setup-XXXX**, and join with the setup network password `sensornode-setup`. Stay connected if your device reports that the network has no internet.
2. Open **Cry Monitor Sensor Setup** when the captive portal appears. If it does not open automatically, visit `http://192.168.4.1` in your browser while still connected to **SensorNode-Setup-XXXX**.
3. In **Nearby networks**, select your household 2.4 GHz Wi-Fi network. This fills **SSID** with its name. If it is missing from the list, select **Manual entry** and type the exact network name in **SSID**. Enter your household Wi-Fi password in **Password**.
4. Paste the one-use code in **Receiver pairing code**. Hyphens and spaces are optional. Select **Validate and connect**.
5. Wait while the ESP32 joins your Wi-Fi and validates the receiver. The setup network disconnects during this check. On success, the ESP32 saves its settings and restarts. Rejoin the household Wi-Fi on your setup device. The serial log shows `Provisioning succeeded` before restart and `Live trigger ready` after boot. [Open the serial monitor](#flash-and-verify).

If **SensorNode-Setup-XXXX** comes back after validation, rejoin it and read **Last error** in the portal. For a discovery error, check that both devices are on the same LAN and can reach each other. If the setup window expires after 15 minutes, tap **EN/RESET** with **BOOT** released to reopen it.

The ESP32 can sleep between sounds and connects to Wi-Fi when it has a candidate clip to send. Continue with [Home Assistant setup](../automation/deployment/README.md#configure-home-assistant) and the [manual cry test](../automation/deployment/README.md#verify-the-complete-path).
