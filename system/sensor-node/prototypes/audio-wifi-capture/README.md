# One-shot Wi-Fi audio capture

Record one three-second clip after startup and transfer it to a computer as a WAV. Connect the [I²S microphone](../../README.md#wire-the-hardware) first.

## Build and upload

From `system/sensor-node`, [prepare the build tools](../README.md#prepare-to-build) and [set `ESP_PORT`](../README.md#choose-the-serial-port). Close any serial monitor before uploading. Follow the [BOOT prompt](../README.md#upload-an-esp32-s3-prototype) when the uploader asks.

Create the [temporary local header](../README.md#build-with-local-wi-fi-settings) with `SENSOR_NODE_LAB_WIFI_SSID`, `SENSOR_NODE_LAB_WIFI_PASSWORD`, and `SERVER_HOST`. Set `SERVER_HOST` to the LAN IPv4 address of the capture computer. Start its listener with `python prototypes/audio-wifi-capture/receive_pcm_clip.py` from `system/sensor-node` and make TCP port 3333 available there.

```sh
PLATFORMIO_BUILD_FLAGS="-include $lab_config" ./scripts/pio-app.sh audio-wifi-capture run
python scripts/flash_sensor.py --port "$ESP_PORT" \
  --build-dir prototypes/audio-wifi-capture/.pio/build/esp32-s3-devkitc-1 \
  --wait-for-download 60
```

## Serial and expected output

```sh
pio device monitor --port "$ESP_PORT" --baud 115200 --rts 0 --dtr 0
```

The ESP32 waits about ten seconds, captures audio, and prints `STATUS:SEND_OK` when it uploads successfully. The host saves a WAV in the listener’s `captures` folder. Use `--output-dir` on the listener to choose another folder.
