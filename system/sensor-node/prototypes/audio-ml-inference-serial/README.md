# V1 model inference over serial

Feed prepared int8 features to the ESP32-S3 and compare its V1 trigger score with TensorFlow Lite on the host. Run the host tool with the [ESP32 training dependencies](../../../../ml/README.md#esp32-trigger).

## Build and upload

From `system/sensor-node`, [prepare the build tools](../README.md#prepare-to-build) and [set `ESP_PORT`](../README.md#choose-the-serial-port). Close any serial monitor before uploading. Follow the [BOOT prompt](../README.md#upload-an-esp32-s3-prototype) when the uploader asks.

```sh
./scripts/pio-app.sh audio-ml-inference-serial run
python scripts/flash_sensor.py --port "$ESP_PORT" \
  --build-dir prototypes/audio-ml-inference-serial/.pio/build/esp32-s3-devkitc-1 \
  --wait-for-download 60
```

## Serial and expected output

```sh
pio device monitor --port "$ESP_PORT" --baud 115200 --rts 0 --dtr 0
```

The startup log shows `MODEL_READY` with the input shape and quantization settings. The board prints `MODEL_RESULT` after the host sends input.

Close the monitor and use the [UART-only connection](../README.md#serial-runners) before running the comparison. Replace `/path/to/wavs` with a folder of mono WAVs. `--model-dir` and `--config` let you point to matching V1 artifacts elsewhere.

```sh
python prototypes/audio-ml-inference-serial/run_serial_inference.py \
  --port "$ESP_PORT" --output-dir /tmp/serial-parity /path/to/wavs
```
