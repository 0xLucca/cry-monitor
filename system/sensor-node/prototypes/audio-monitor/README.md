# Audio monitor

Read the microphone’s average level and estimated frequency in real time. This is a quick way to check the [I²S microphone wiring](../../README.md#wire-the-hardware).

## Build and upload

From `system/sensor-node`, [prepare the build tools](../README.md#prepare-to-build) and [set `ESP_PORT`](../README.md#choose-the-serial-port). Close any serial monitor before uploading. Follow the [BOOT prompt](../README.md#upload-an-esp32-s3-prototype) when the uploader asks.

```sh
./scripts/pio-app.sh audio-monitor run
python scripts/flash_sensor.py --port "$ESP_PORT" \
  --build-dir prototypes/audio-monitor/.pio/build/esp32-s3-devkitc-1 \
  --wait-for-download 60
```

## Serial and expected output

```sh
pio device monitor --port "$ESP_PORT" --baud 115200 --rts 0 --dtr 0
```

The monitor prints `avg=` and `freq=` values. Make a sound near the microphone and check that the level changes.

For a live graph, close the monitor and run `python prototypes/audio-monitor/plot_microphone_level.py --port "$ESP_PORT"` from `system/sensor-node` with matplotlib and pyserial installed.
