# Firmware and audio experiments

Run the commands from this directory. Use a host Python environment with the ESP32 training requirements and pyserial. Build a firmware variant with `../scripts/pio-app.sh APP run`. The host commands that take a serial port require a board already running the named variant. Set the port to the board's USB device and keep RTS and DTR inactive.

## Serial inference parity

Build `audio-ml-inference-serial`. Run `python audio-ml-inference-serial/run_serial_inference.py --port "$ESP_PORT" --output-dir /tmp/serial-parity /path/to/wavs`. The host sends test windows to the board and compares the scores with the same int8 model in TensorFlow Lite. Use any mono WAV set and inspect the per-window differences.

## Rerecord labeled samples

Build `audio-dataset-rerecord`. Put the speaker at a fixed distance from the ESP32 microphone. Connect the host and board to the same LAN. Run `python audio-dataset-rerecord/rerecord_dataset.py --serial-port "$ESP_PORT" --source-root /path/to/labeled-wavs --output-root /tmp/rerecorded --server-host "$HOST_LAN_IP"`. The host plays each source WAV and stores the returned microphone recording under its original class. The default player is macOS `afplay`.
