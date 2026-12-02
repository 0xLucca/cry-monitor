# Cry trigger audio frontend

Run the trigger’s audio preprocessing on a bundled synthetic clip. The board prints the raw and normalized log-mel features for comparison with Python.

## Build and upload

From `system/sensor-node`, [prepare the build tools](../README.md#prepare-to-build) and [set `ESP_PORT`](../README.md#choose-the-serial-port). Close any serial monitor before uploading. Follow the [BOOT prompt](../README.md#upload-an-esp32-s3-prototype) when the uploader asks.

```sh
./scripts/pio-app.sh audio-ml-trigger run
python scripts/flash_sensor.py --port "$ESP_PORT" \
  --build-dir prototypes/audio-ml-trigger/.pio/build/esp32-s3-devkitc-1 \
  --wait-for-download 60
```

## Serial and expected output

```sh
pio device monitor --port "$ESP_PORT" --baud 115200 --rts 0 --dtr 0
```

Look for `FRONTEND_STATS`, the two feature matrices, and `FRONTEND_DONE`. If the startup dump has already passed, tap **EN/RESET** with **BOOT** released while the monitor is open.

Save the serial output to a local file and pass it as `--dump` to `compare_frontend_dump.py`. Use `--reference-dir` for the matching files from `ml/esp32_trigger_model/frontend_reference.py`.
