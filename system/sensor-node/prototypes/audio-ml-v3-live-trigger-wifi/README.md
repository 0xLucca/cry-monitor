# V3 live ML trigger

Run the V3 trigger continuously with the [I²S microphone](../../README.md#wire-the-hardware) and send clips to the receiver over TLS. This is the always-on variant used in the [power comparison](../ina219-power-monitor/README.md).

## Build and upload

From `system/sensor-node`, [prepare the build tools](../README.md#prepare-to-build) and [set `ESP_PORT`](../README.md#choose-the-serial-port). Close any serial monitor before uploading. Follow the [BOOT prompt](../README.md#upload-an-esp32-s3-prototype) when the uploader asks.

Start the [receiver server](../../../automation/deployment/README.md#start-the-stack). On a fresh sensor, enter your Wi-Fi details and one-use pairing code in the [setup portal](../../README.md#enroll-the-sensor).

```sh
./scripts/pio-app.sh audio-ml-v3-live-trigger-wifi run
python scripts/flash_sensor.py --port "$ESP_PORT" \
  --build-dir prototypes/audio-ml-v3-live-trigger-wifi/.pio/build/esp32-s3-devkitc-1 \
  --wait-for-download 60
```

## Serial and expected output

```sh
pio device monitor --port "$ESP_PORT" --baud 115200 --rts 0 --dtr 0
```

Look for `Live trigger ready`. Play a cry sample and watch for `TRIGGER_VALID` and `UPLOAD_DONE` with the same sequence number. The receiver evaluates the uploaded clip.
