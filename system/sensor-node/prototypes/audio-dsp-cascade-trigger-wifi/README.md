# DSP cascade trigger

Listen continuously and use audio filters to select candidate cries for upload. Connect the [I²S microphone](../../README.md#wire-the-hardware).

## Build and upload

From `system/sensor-node`, [prepare the build tools](../README.md#prepare-to-build) and [set `ESP_PORT`](../README.md#choose-the-serial-port). Close any serial monitor before uploading. Follow the [BOOT prompt](../README.md#upload-an-esp32-s3-prototype) when the uploader asks.

In the [temporary local header](../README.md#build-with-local-wi-fi-settings), set `SENSOR_NODE_LAB_WIFI_SSID`, `SENSOR_NODE_LAB_WIFI_PASSWORD`, and `SENSOR_NODE_LAB_RECEIVER_HOST`. Use the address of the computer running `python prototypes/audio-dsp-cascade-trigger-wifi/receive_triggered_pcm.py` on TCP port 3333.

```sh
PLATFORMIO_BUILD_FLAGS="-include $lab_config" ./scripts/pio-app.sh audio-dsp-cascade-trigger-wifi run
python scripts/flash_sensor.py --port "$ESP_PORT" \
  --build-dir prototypes/audio-dsp-cascade-trigger-wifi/.pio/build/esp32-s3-devkitc-1 \
  --wait-for-download 60
```

## Serial and expected output

```sh
pio device monitor --port "$ESP_PORT" --baud 115200 --rts 0 --dtr 0
```

Play a cry sample near the microphone and watch for `STATUS:TRIGGERED`. The listener saves each successfully uploaded clip as a WAV with metadata.

For a host-only test, run `python prototypes/audio-dsp-cascade-trigger-wifi/evaluate_wavs.py /path/to/test-wavs` with your WAV folder and the [ESP32 training dependencies](../../../../ml/README.md#esp32-trigger). To save timestamped serial output, close the monitor and pass `"$ESP_PORT"` to `log_serial_with_timestamps.py` in this directory.
