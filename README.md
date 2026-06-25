# Cry Monitor

The sensor captures microphone audio over I²S. Build the firmware with PlatformIO and the Espressif ESP-IDF framework.

```sh
cd system/sensor-node
pio run
```

Select an experiment from the repository root with `system/sensor-node/scripts/pio-app.sh APP run`. The default ESP32-S3 microphone wiring uses GPIO4 for BCLK, GPIO5 for WS, and GPIO6 for data.

[Train and export the models](ml/README.md).

[Repeat the firmware and audio experiments](system/sensor-node/prototypes/README.md).
