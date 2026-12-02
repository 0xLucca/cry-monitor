# Sound trigger monitor

Watch the digital output from a sound comparator while adjusting its sensitivity. Connect its `DO` or `OUT` pin to GPIO8 and share ground with the ESP32-S3. Use the [sensor wiring guide](../../README.md#wire-the-hardware).

## Build and upload

From `system/sensor-node`, [prepare the build tools](../README.md#prepare-to-build) and [set `ESP_PORT`](../README.md#choose-the-serial-port). Close any serial monitor before uploading. Follow the [BOOT prompt](../README.md#upload-an-esp32-s3-prototype) when the uploader asks.

```sh
./scripts/pio-app.sh sound-trigger-monitor run
python scripts/flash_sensor.py --port "$ESP_PORT" \
  --build-dir prototypes/sound-trigger-monitor/.pio/build/esp32-s3-devkitc-1 \
  --wait-for-download 60
```

## Serial and expected output

```sh
pio device monitor --port "$ESP_PORT" --baud 115200 --rts 0 --dtr 0
```

Look for `STATUS:READY`, then the raw pin level and edge counts. A sound should briefly pull the active-low output low. Adjust the comparator so the output stays high in a quiet room.
