# V3 model inference over serial

Compare V3 model scores on the host and the ESP32-S3 using identical int8 features. The host tool uses the [ESP32 training dependencies](../../../../ml/README.md#esp32-trigger).

## Build and upload

From `system/sensor-node`, [prepare the build tools](../README.md#prepare-to-build) and [set `ESP_PORT`](../README.md#choose-the-serial-port). Close any serial monitor before uploading. Follow the [BOOT prompt](../README.md#upload-an-esp32-s3-prototype) when the uploader asks.

```sh
./scripts/pio-app.sh audio-ml-v3-inference-serial run
python scripts/flash_sensor.py --port "$ESP_PORT" \
  --build-dir prototypes/audio-ml-v3-inference-serial/.pio/build/esp32-s3-devkitc-1 \
  --wait-for-download 60
```

## Serial and expected output

```sh
pio device monitor --port "$ESP_PORT" --baud 115200 --rts 0 --dtr 0
```

Look for `MODEL_READY` when the board boots. The comparison tool prints the host score, ESP32 score, and absolute error for each WAV.

Close the monitor and use the [UART-only connection](../README.md#serial-runners) for the comparison. Replace `/path/to/sample.wav` with a 16 kHz mono PCM16 file at least one second long.

```sh
python prototypes/audio-ml-v3-inference-serial/verify_tflm_parity.py \
  --port "$ESP_PORT" /path/to/sample.wav
```
