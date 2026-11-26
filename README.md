# Cry Monitor

The ESP32-S3 listens for possible cries. A Linux computer confirms and classifies them, then sends episode events to Home Assistant over MQTT.

## Set up the system

Use a 64-bit Linux computer and an ESP32-S3 with 16 MB flash and octal PSRAM. The sensor needs a 3.3 V I²S microphone, an active-low sound comparator and 2.4 GHz Wi-Fi on the same network as the Linux computer. The setup examples use Ubuntu commands.

1. [Start the receiver and Home Assistant on Linux](system/automation/deployment/README.md).
2. [Wire and flash the ESP32-S3](system/sensor-node/README.md).
3. [Choose Wi-Fi and pair the ESP32 in its setup portal](system/sensor-node/README.md#enroll-the-sensor).
4. [Connect Home Assistant to MQTT and set up phone alerts](system/automation/deployment/README.md#configure-home-assistant).
5. [Play a cry sample and verify the event](system/automation/deployment/README.md#verify-the-complete-path), or [run the automated acoustic test from a Mac](system/automation/deployment/tests/README.md).

[Train and export the models](ml/README.md).

[Repeat the firmware and audio experiments](system/sensor-node/prototypes/README.md).

[Repeat the INA219 current comparison](system/sensor-node/prototypes/ina219-power-monitor/README.md).

## Local checks

Run these commands from the repository root. Install the Python dependencies for each component in its own environment. The trigger tests use pytest. The receiver graph-parity tests also use onnx.

```sh
(cd ml/esp32_trigger_model && python -m pytest -q tests)
python -m unittest discover -s ml/raspberry_detection_model/tests
python -m unittest discover -s system/automation/deployment/tests
python system/sensor-node/tests/run_wifi_station_test.py
python system/sensor-node/tests/run_receiver_pairing_test.py
```

The acoustic class names describe learned sound patterns. They do not establish the cause of an infant's cry.
