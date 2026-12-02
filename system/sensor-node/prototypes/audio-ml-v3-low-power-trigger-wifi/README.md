# V3 low-power ML trigger

Sleep when the room is quiet, wake on sound, and use the V3 model to decide whether to send a clip. Connect both the I²S microphone and active-low comparator to the [sensor wiring](../../README.md#wire-the-hardware).

## Build and upload

From `system/sensor-node`, [prepare the build tools](../README.md#prepare-to-build) and [set `ESP_PORT`](../README.md#choose-the-serial-port). Close any serial monitor before uploading. Follow the [BOOT prompt](../README.md#upload-an-esp32-s3-prototype) when the uploader asks.

Start the [receiver server](../../../automation/deployment/README.md#start-the-stack). On a fresh sensor, enter your Wi-Fi details and pairing code in the [setup portal](../../README.md#enroll-the-sensor).

```sh
./scripts/pio-app.sh audio-ml-v3-low-power-trigger-wifi run
python scripts/flash_sensor.py --port "$ESP_PORT" \
  --build-dir prototypes/audio-ml-v3-low-power-trigger-wifi/.pio/build/esp32-s3-devkitc-1 \
  --wait-for-download 60
```

## Serial and expected output

```sh
pio device monitor --port "$ESP_PORT" --baud 115200 --rts 0 --dtr 0
```

Look for `STATUS:SLEEP` after about ten quiet seconds. Play a cry sample and expect `STATUS:WAKE SOURCE:SOUND_TRIGGER`. A valid candidate produces `TRIGGER_VALID` and a successful transfer produces `UPLOAD_DONE`.
