# Sound trigger deep sleep

Check that the active-low sound comparator can wake the ESP32-S3 from deep sleep. Connect the comparator to GPIO8 using the [sensor wiring guide](../../README.md#wire-the-hardware).

## Build and upload

From `system/sensor-node`, [prepare the build tools](../README.md#prepare-to-build) and [set `ESP_PORT`](../README.md#choose-the-serial-port). Close any serial monitor before uploading. Follow the [BOOT prompt](../README.md#upload-an-esp32-s3-prototype) when the uploader asks.

```sh
./scripts/pio-app.sh sound-trigger-deep-sleep run
python scripts/flash_sensor.py --port "$ESP_PORT" \
  --build-dir prototypes/sound-trigger-deep-sleep/.pio/build/esp32-s3-devkitc-1 \
  --wait-for-download 60
```

## Serial and expected output

```sh
pio device monitor --port "$ESP_PORT" --baud 115200 --rts 0 --dtr 0
```

After about ten seconds of quiet, expect `STATUS:SLEEP`. Make a sound near the comparator and look for `STATUS:WAKE SOURCE:SOUND_TRIGGER` after the board wakes.
