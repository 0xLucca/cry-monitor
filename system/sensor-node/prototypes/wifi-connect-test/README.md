# Wi-Fi connection test

Check whether the ESP32-S3 can join a 2.4 GHz Wi-Fi network and get an IP address.

## Build and upload

From `system/sensor-node`, [prepare the build tools](../README.md#prepare-to-build) and [set `ESP_PORT`](../README.md#choose-the-serial-port). Close any serial monitor before uploading. Follow the [BOOT prompt](../README.md#upload-an-esp32-s3-prototype) when the uploader asks.

In the [temporary local header](../README.md#build-with-local-wi-fi-settings), fill in `SENSOR_NODE_LAB_WIFI_SSID` and `SENSOR_NODE_LAB_WIFI_PASSWORD`.

```sh
PLATFORMIO_BUILD_FLAGS="-include $lab_config" ./scripts/pio-app.sh wifi-connect-test run
python scripts/flash_sensor.py --port "$ESP_PORT" \
  --build-dir prototypes/wifi-connect-test/.pio/build/esp32-s3-devkitc-1 \
  --wait-for-download 60
```

## Serial and expected output

```sh
pio device monitor --port "$ESP_PORT" --baud 115200 --rts 0 --dtr 0
```

Expect `STATUS:WIFI_ASSOCIATED`, then `STATUS:WIFI_CONNECTED` and the assigned IP address. `STATUS:CONNECTED_HEARTBEAT` shows the connection is still up.
