# Acoustic end-to-end test

The automated test uses a Mac to play a cry WAV and follow it through the ESP32 microphone, Linux receiver, and a live MQTT subscription. It saves a report and exits with status 0 when every required check passes. A confirmed test cry runs the configured Home Assistant phone alerts.

To test manually, [play a sample near the sensor and watch for a cry event in Home Assistant](../README.md#verify-the-complete-path).

## Prepare the test

Run from the repository root on macOS with the [Linux receiver and Home Assistant configured](../README.md). Set up SSH key access to the receiver and verify its host key by connecting once before the test. Check that `ssh your-receiver-ssh-alias docker ps` works without a prompt. Both computers should have synchronized clocks.

Connect the ESP32 by USB and place its microphone near the speaker. Close other serial monitors. Obtain its current IP from the router or the sensor's Wi-Fi log. Provide a licensed or locally recorded **PCM16 WAV**, preferably 12 to 20 seconds of clear crying. Audio datasets and test recordings are not distributed with this repository.

```sh
python3 -m venv .venv-acoustic
.venv-acoustic/bin/python -m pip install sounddevice==0.5.3 pyserial==3.5
.venv-acoustic/bin/python -m sounddevice
ls /dev/cu.*
```

Choose the exact speaker name from the device list. The playback helper opens that specific output stream. It keeps the default output and system sound output selected, so headphones can continue playing other audio. It temporarily sets the selected speaker's volume and mute controls and restores both after playback. The helper requires a macOS device with master volume and mute controls, as provided by MacBook Pro Speakers.

## Run the complete test

Replace the example SSH alias, serial port, sensor IP and WAV path with your values. Each run needs a new output directory. Start the test when the receiver is idle.

```sh
.venv-acoustic/bin/python system/automation/deployment/tests/acoustic_e2e.py \
  /path/to/cry-12s.wav \
  --host your-receiver-ssh-alias \
  --port /dev/cu.usbmodemYOUR_DEVICE \
  --sensor-ip 192.168.1.50 \
  --device 'MacBook Pro Speakers' \
  --speaker-volume 0.55 \
  --output measurements/acoustic-e2e-first-run
```

The default Compose project is `cry-monitor` and the expected sensor name is `nursery-esp32-01`. Override these with `--project` and `--sensor-node` if needed. If the SSH alias's saved address is stale, pass `--ssh-option HostName=CURRENT_RECEIVER_IP` and `--ssh-option HostKeyAlias=TRUSTED_RECEIVER_HOSTNAME`. SSH host-key verification remains enabled.

The test starts MQTT and serial observation before playback. It waits 25 seconds after playback for the default 15-second episode timeout. If `CRY_EPISODE_GAP_SECONDS` is larger, increase `--settle-seconds` to at least that value plus 10 seconds. Serial RTS and DTR stay inactive throughout the run, and the monitor sends no commands. The test reads the receiver's database and logs. The new production data are the test episode and its MQTT and notification records.

## Read the result

`result.json` reports each required check.

- Playback completed on the selected speaker, with no stream underrun.
- Default audio routing stayed selected and speaker settings were restored.
- The ESP32 logged matching `TRIGGER_VALID` and `UPLOAD_DONE` sequence numbers.
- The TLS gateway accepted the specified physical sensor, authenticated its saved PSK identity, received the 160,036-byte PCM2 frame and returned the 4-byte application acknowledgment.
- The receiver confirmed the same event ID observed by the live MQTT subscriber.
- A fresh `+/v1/cry/events` message arrived at QoS 1, and its outbox record shows broker acknowledgment. Initial retained messages do not count as test success.
- The episode ended and returned to idle after playback.

The report also lists Home Assistant notification acknowledgments. These confirm that Home Assistant completed its configured notification actions. They do not independently establish that a phone displayed the notification.

The evidence directory contains the ESP32 log, MQTT messages, source WAV hash and playback settings, receiver event records, and service logs. `measurements/` is ignored by Git. Keep evidence locally or review it before sharing, because device and network identifiers may appear in logs.

If playback succeeds but no trigger appears, check speaker proximity, microphone wiring and the sound comparator threshold. If the ESP32 triggers but upload fails, inspect the Wi-Fi and TLS logs. If the receiver rejects the clip, try another clear sample or move the speaker closer to the microphone.

Playback uses the explicit `device` argument of a [sounddevice output stream](https://python-sounddevice.readthedocs.io/en/latest/api/raw-streams.html). The MQTT observer uses Home Assistant's MQTT credentials and prints only event payloads.
