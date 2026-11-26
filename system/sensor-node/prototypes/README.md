# Firmware and audio experiments

Run the commands from this directory. Use a host Python environment with the ESP32 training requirements and pyserial. In `../scripts/pio-app.sh APP run`, replace `APP` with the prototype folder name.

## Wi-Fi and receiver settings

| Prototype | Values to set |
| --- | --- |
| `wifi-connect-test` | Set the Wi-Fi name and password in the local header below. |
| `audio-wifi-capture` | Set the Wi-Fi name and password and set `SERVER_HOST` to the LAN IPv4 address of the computer running `audio-wifi-capture/receive_pcm_clip.py`. |
| `audio-dataset-rerecord` | Set the Wi-Fi name and password. Pass the playback computer's LAN IPv4 address to `rerecord_dataset.py` as `--server-host`. |
| `audio-dsp-cascade-trigger-wifi`, `audio-ml-live-trigger-wifi` | Set the Wi-Fi name and password and set `SENSOR_NODE_LAB_RECEIVER_HOST` to the LAN IPv4 address of the computer running the prototype's `receive_triggered_pcm.py`. |
| `audio-ml-v3-live-trigger-wifi`, `audio-ml-v3-low-power-trigger-wifi`, `secure-connectivity-test`, `security-setup-test` | Enter the Wi-Fi name, password, and one-use pairing code in the [sensor setup portal](../README.md#enroll-the-sensor) when enrolling a fresh sensor. The sensor discovers the receiver address. |

The lab audio listeners use plain TCP on port 3333. For the capture and trigger builds, start the corresponding Python listener on a computer with that port available. Use its address on the same test network as the ESP32. On Linux, `ip -br -4 address` lists the computer's interfaces and addresses.

### Build with local Wi-Fi settings

Create a temporary header outside the repository and open it in an editor.

```sh
lab_config=$(mktemp /tmp/cry-monitor-lab.XXXXXX)
nano "$lab_config"
```

Paste the definitions used by your prototype and replace their example values. Use the exact 2.4 GHz Wi-Fi network name and its password. The lab builds accept up to 31 bytes for the network name and 63 bytes for the password. Keep the double quotes and escape any quotes or backslashes inside the values as `\"` or `\\`.

```c
#define SENSOR_NODE_LAB_WIFI_SSID "YOUR_WIFI_SSID"
#define SENSOR_NODE_LAB_WIFI_PASSWORD "YOUR_WIFI_PASSWORD"
#define SENSOR_NODE_LAB_RECEIVER_HOST "RECEIVER_LAN_IP"
#define SERVER_HOST "CAPTURE_HOST_LAN_IP"
```

After saving the header, set `lab_app` to your prototype and build. Remove the temporary header after the build. The compiled firmware contains the credentials, so keep the build output private.

```sh
lab_app=audio-dsp-cascade-trigger-wifi
PLATFORMIO_BUILD_FLAGS="-include $lab_config" ../scripts/pio-app.sh "$lab_app" run
rm "$lab_config"
```

## Serial ports and local files

Use `pio device list` to find the board's or UART adapter's serial port. Set `ESP_PORT` to that port, for example `ESP_PORT=/dev/ttyUSB0`. If you use the PlatformIO monitor, pass `--rts 0 --dtr 0`.

The legacy inference and rerecording runners toggle RTS and DTR on their serial adapters. For these two runners, use a 3.3 V UART adapter wired through TX, RX and ground only, with the boot and reset lines disconnected from the adapter. Tap **EN/RESET** with **BOOT** released once the runner starts waiting for the firmware.

## Serial inference parity

Build `audio-ml-inference-serial`. Run `python audio-ml-inference-serial/run_serial_inference.py --port "$ESP_PORT" --output-dir /tmp/serial-parity /path/to/wavs`. The host sends test windows to the board and compares the scores with the same int8 model in TensorFlow Lite. Use any mono WAV set and inspect the per-window differences.

Replace `/path/to/wavs` with your WAV directory. Pick a local destination for `--output-dir` if you want to keep the results outside `/tmp`. Use `--model-dir` and `--config` to point to the model artifacts and frontend config that match the firmware if they are stored elsewhere.

## Rerecord labeled samples

Build `audio-dataset-rerecord`. Put the speaker at a fixed distance from the ESP32 microphone. Connect the host and board to the same LAN. Run `python audio-dataset-rerecord/rerecord_dataset.py --serial-port "$ESP_PORT" --source-root /path/to/labeled-wavs --output-root /tmp/rerecorded --server-host "$HOST_LAN_IP"`. The host plays each source WAV and stores the returned microphone recording under its original class. The default player is macOS `afplay`.

Set `HOST_LAN_IP` to the playback computer's IPv4 address on the test network. Set `--source-root` to your labeled WAV directory and `--output-root` to a local folder for the microphone recordings and run logs.

## Filtering and conditioning

From `audio-filter-experiment`, run `python generate_assets.py --original-wav /path/to/reference.wav --recorded-wav /path/to/microphone.wav` with matching clips at least three seconds long. Build `audio-filter-experiment` to compare the raw and conditioned windows on the ESP32. The checked-in fixture uses synthetic tones so you can build before collecting recordings. Run `python validate_firmware_conditioning.py --original-wav /path/to/reference.wav --recorded-wav /path/to/microphone.wav` to compare both filter implementations on the host. For a host-side dataset comparison, see the command-line options in `audio-input-conditioning/preprocess_rerecorded_dataset.py` and `compare_inference_against_references.py`.

Use the original playback WAV for `--original-wav` and the matching ESP32 microphone recording for `--recorded-wav` in both commands.

The earlier `audio-ml-trigger` frontend prototype also includes a synthetic fixture. To regenerate both the firmware input and matching host reference from your own audio, run `frontend_reference.py --help` in `ml/esp32_trigger_model`.

## DSP cascade

Build `audio-dsp-cascade-trigger-wifi`. For a host-only run, use `python audio-dsp-cascade-trigger-wifi/evaluate_wavs.py /path/to/test-wavs`. On hardware, play the same WAVs and capture the timestamped trigger decisions with `log_serial_with_timestamps.py` in the prototype directory. Keep the playback level, distance, and sample set fixed when comparing trigger variants.

Replace `/path/to/test-wavs` with your test set. Pass `"$ESP_PORT"` to `log_serial_with_timestamps.py` to log your board's output. Use the local Wi-Fi settings above when building for the hardware test.

The [power experiment](ina219-power-monitor/README.md) uses the same audio schedule for both firmware modes.
