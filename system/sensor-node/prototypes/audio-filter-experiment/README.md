# Audio filter experiment

Compare the trigger model’s scores for raw and conditioned audio. The firmware runs the bundled synthetic example first, then repeats the comparison with live input from the [I²S microphone](../../README.md#wire-the-hardware).

## Build and upload

From `system/sensor-node`, [prepare the build tools](../README.md#prepare-to-build) and [set `ESP_PORT`](../README.md#choose-the-serial-port). Close any serial monitor before uploading. Follow the [BOOT prompt](../README.md#upload-an-esp32-s3-prototype) when the uploader asks.

```sh
./scripts/pio-app.sh audio-filter-experiment run
python scripts/flash_sensor.py --port "$ESP_PORT" \
  --build-dir prototypes/audio-filter-experiment/.pio/build/esp32-s3-devkitc-1 \
  --wait-for-download 60
```

## Serial and expected output

```sh
pio device monitor --port "$ESP_PORT" --baud 115200 --rts 0 --dtr 0
```

Look for `FILTER_EXPERIMENT_DONE` after the bundled comparison. Play a sample near the microphone and watch for `LIVE_CAPTURE_BEGIN`, `LIVE_FILTER_RESULT`, and `LIVE_CAPTURE_DONE`.

To generate an example from your own audio, run `python generate_assets.py --original-wav /path/to/reference.wav --recorded-wav /path/to/microphone.wav` from this prototype’s directory. Use matching playback and microphone clips of at least three seconds. Run `validate_firmware_conditioning.py` with the same two inputs for the host comparison.
