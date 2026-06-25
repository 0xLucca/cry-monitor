# Firmware and audio experiments

Run the commands from this directory. Use a host Python environment with the ESP32 training requirements and pyserial. Build a firmware variant with `../scripts/pio-app.sh APP run`. The host commands that take a serial port require a board already running the named variant. Set the port to the board's USB device and keep RTS and DTR inactive.

## Serial inference parity

Build `audio-ml-inference-serial`. Run `python audio-ml-inference-serial/run_serial_inference.py --port "$ESP_PORT" --output-dir /tmp/serial-parity /path/to/wavs`. The host sends test windows to the board and compares the scores with the same int8 model in TensorFlow Lite. Use any mono WAV set and inspect the per-window differences.
