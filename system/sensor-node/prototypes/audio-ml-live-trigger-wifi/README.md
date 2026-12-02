# V1 live ML trigger

Run the V1 trigger model continuously on the [I²S microphone](../../README.md#wire-the-hardware) and send candidate clips to a lab listener.

## Build and upload

From `system/sensor-node`, [prepare the build tools](../README.md#prepare-to-build) and [set `ESP_PORT`](../README.md#choose-the-serial-port). Close any serial monitor before uploading. Follow the [BOOT prompt](../README.md#upload-an-esp32-s3-prototype) when the uploader asks.

Set `SENSOR_NODE_LAB_WIFI_SSID`, `SENSOR_NODE_LAB_WIFI_PASSWORD`, and `SENSOR_NODE_LAB_RECEIVER_HOST` in the [temporary local header](../README.md#build-with-local-wi-fi-settings). Use the address of the computer running `python prototypes/audio-ml-live-trigger-wifi/receive_triggered_pcm.py` on TCP port 3333.

```sh
PLATFORMIO_BUILD_FLAGS="-include $lab_config" ./scripts/pio-app.sh audio-ml-live-trigger-wifi run
python scripts/flash_sensor.py --port "$ESP_PORT" \
  --build-dir prototypes/audio-ml-live-trigger-wifi/.pio/build/esp32-s3-devkitc-1 \
  --wait-for-download 60
```

## Serial and expected output

```sh
pio device monitor --port "$ESP_PORT" --baud 115200 --rts 0 --dtr 0
```

Look for `Live trigger ready`. Play a cry sample and watch for `STATUS:TRIGGERED`. Confirm the host listener saves a WAV after a successful upload.
