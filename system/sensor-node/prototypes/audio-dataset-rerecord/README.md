# Dataset rerecording

Replay labeled WAVs from a computer and save what the ESP32-S3 microphone hears. Use the [microphone wiring](../../README.md#wire-the-hardware) and put the microphone at a fixed distance from the speaker.

## Build and upload

From `system/sensor-node`, [prepare the build tools](../README.md#prepare-to-build) and [set `ESP_PORT`](../README.md#choose-the-serial-port). Close any serial monitor before uploading. Follow the [BOOT prompt](../README.md#upload-an-esp32-s3-prototype) when the uploader asks.

Fill in `SENSOR_NODE_LAB_WIFI_SSID` and `SENSOR_NODE_LAB_WIFI_PASSWORD` in the [temporary local header](../README.md#build-with-local-wi-fi-settings). Put the ESP32 and playback computer on the same network.

```sh
PLATFORMIO_BUILD_FLAGS="-include $lab_config" ./scripts/pio-app.sh audio-dataset-rerecord run
python scripts/flash_sensor.py --port "$ESP_PORT" \
  --build-dir prototypes/audio-dataset-rerecord/.pio/build/esp32-s3-devkitc-1 \
  --wait-for-download 60
```

## Serial and expected output

```sh
pio device monitor --port "$ESP_PORT" --baud 115200 --rts 0 --dtr 0
```

Look for `REC_READY`. The host runner starts playback and records a WAV for each successful capture. The ESP32 prints `REC_UPLOAD_DONE` when it sends a clip.

## Run the host script

Close the monitor and use the [UART-only connection](../README.md#serial-runners). Set `HOST_LAN_IP` to the playback computer’s LAN IPv4 address. Replace `/path/to/labeled-wavs` with your input folder. The default player is macOS `afplay`.

```sh
python prototypes/audio-dataset-rerecord/rerecord_dataset.py \
  --serial-port "$ESP_PORT" --server-host "$HOST_LAN_IP" \
  --source-root /path/to/labeled-wavs --output-root /tmp/rerecorded
```
