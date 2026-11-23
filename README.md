# Cry Monitor

An ESP32-S3 monitors an I²S microphone for candidate cries. A Raspberry Pi runs the second-stage detector on the audio, classifies confirmed cries into five acoustic patterns, and publishes episode events to Home Assistant over MQTT. Build the firmware with PlatformIO and the Espressif ESP-IDF framework.

```sh
cd system/sensor-node
pio run
```

Select an experiment from the repository root with `system/sensor-node/scripts/pio-app.sh APP run`. The default ESP32-S3 microphone wiring uses GPIO4 for BCLK, GPIO5 for WS, and GPIO6 for data.

[Train and export the models](ml/README.md).

[Repeat the firmware and audio experiments](system/sensor-node/prototypes/README.md).

[Set up the Raspberry Pi receiver and Home Assistant](system/automation/deployment/README.md).

[Repeat the INA219 current comparison](system/sensor-node/prototypes/ina219-power-monitor/README.md).

[Run the acoustic end-to-end test](system/automation/deployment/tests/README.md) to play a cry through a selected speaker and verify ESP32 detection, Pi processing and MQTT delivery.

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
