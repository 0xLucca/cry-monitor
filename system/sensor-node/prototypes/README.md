# Firmware and audio experiments

Run the commands from this directory. Use a host Python environment with the ESP32 training requirements and pyserial. Build a firmware variant with `../scripts/pio-app.sh APP run`. The host commands that take a serial port require a board already running the named variant. Set the port to the board's USB device and keep RTS and DTR inactive.

## Serial inference parity

Build `audio-ml-inference-serial`. Run `python audio-ml-inference-serial/run_serial_inference.py --port "$ESP_PORT" --output-dir /tmp/serial-parity /path/to/wavs`. The host sends test windows to the board and compares the scores with the same int8 model in TensorFlow Lite. Use any mono WAV set and inspect the per-window differences.

## Rerecord labeled samples

Build `audio-dataset-rerecord`. Put the speaker at a fixed distance from the ESP32 microphone. Connect the host and board to the same LAN. Run `python audio-dataset-rerecord/rerecord_dataset.py --serial-port "$ESP_PORT" --source-root /path/to/labeled-wavs --output-root /tmp/rerecorded --server-host "$HOST_LAN_IP"`. The host plays each source WAV and stores the returned microphone recording under its original class. The default player is macOS `afplay`.

## Filtering and conditioning

From `audio-filter-experiment`, run `python generate_assets.py --original-wav /path/to/reference.wav --recorded-wav /path/to/microphone.wav` with matching clips at least three seconds long. Build `audio-filter-experiment` to compare the raw and conditioned windows on the ESP32. The checked-in fixture uses synthetic tones so you can build before collecting recordings. Run `python validate_firmware_conditioning.py --original-wav /path/to/reference.wav --recorded-wav /path/to/microphone.wav` to compare both filter implementations on the host. For a host-side dataset comparison, see the command-line options in `audio-input-conditioning/preprocess_rerecorded_dataset.py` and `compare_inference_against_references.py`.

The earlier `audio-ml-trigger` frontend prototype also includes a synthetic fixture. To regenerate both the firmware input and matching host reference from your own audio, run `frontend_reference.py --help` in `ml/esp32_trigger_model`.

## DSP cascade

Build `audio-dsp-cascade-trigger-wifi`. For a host-only run, use `python audio-dsp-cascade-trigger-wifi/evaluate_wavs.py /path/to/test-wavs`. On hardware, play the same WAVs and capture the timestamped trigger decisions with `log_serial_with_timestamps.py` in the prototype directory. Keep the playback level, distance, and sample set fixed when comparing trigger variants.

The [power experiment](ina219-power-monitor/README.md) uses the same audio schedule for both firmware modes.

The early Wi-Fi capture and rerecording prototypes read `SENSOR_NODE_LAB_WIFI_SSID` and `SENSOR_NODE_LAB_WIFI_PASSWORD` at build time. Supply these as quoted C string definitions through local PlatformIO build flags. The production sensor uses the setup portal.
