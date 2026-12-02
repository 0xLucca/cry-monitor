# Setup portal policy test

Check that the sensor’s setup portal closes when its time window expires. This diagnostic starts with the Wi-Fi credentials from an enrolled test board and disables credential saves for the test.

## Build and upload

From `system/sensor-node`, [prepare the build tools](../README.md#prepare-to-build) and [set `ESP_PORT`](../README.md#choose-the-serial-port). Close any serial monitor before uploading. Follow the [BOOT prompt](../README.md#upload-an-esp32-s3-prototype) when the uploader asks.

Use an ESP32-S3 that has already completed [sensor enrollment](../../README.md#enroll-the-sensor).

```sh
./scripts/pio-app.sh security-setup-test run
python scripts/flash_sensor.py --port "$ESP_PORT" \
  --build-dir prototypes/security-setup-test/.pio/build/esp32-s3-devkitc-1 \
  --wait-for-download 60
```

## Serial and expected output

```sh
pio device monitor --port "$ESP_PORT" --baud 115200 --rts 0 --dtr 0
```

Look for `STATUS:SECURITY_SETUP_TEST_READY CREDENTIAL_SAVES:DISABLED`. After the setup window expires, expect `STATUS:SECURITY_SETUP_TEST_EXPIRED` with `HTTP_STOPPED:1` and `WIFI_STOPPED:1`.
