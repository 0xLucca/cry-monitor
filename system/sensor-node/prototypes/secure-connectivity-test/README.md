# Secure connectivity test

Check the ESP32-S3’s Wi-Fi enrollment, receiver discovery, and secure connection with a lightweight ping.

## Build and upload

From `system/sensor-node`, [prepare the build tools](../README.md#prepare-to-build) and [set `ESP_PORT`](../README.md#choose-the-serial-port). Close any serial monitor before uploading. Follow the [BOOT prompt](../README.md#upload-an-esp32-s3-prototype) when the uploader asks.

Start the [receiver server](../../../automation/deployment/README.md#start-the-stack). Pair a fresh board using the Wi-Fi name, password, and one-use code in the [setup portal](../../README.md#enroll-the-sensor). Use the setup network password from that guide.

```sh
./scripts/pio-app.sh secure-connectivity-test run
python scripts/flash_sensor.py --port "$ESP_PORT" \
  --build-dir prototypes/secure-connectivity-test/.pio/build/esp32-s3-devkitc-1 \
  --wait-for-download 60
```

## Serial and expected output

```sh
pio device monitor --port "$ESP_PORT" --baud 115200 --rts 0 --dtr 0
```

`STATUS:CMO1_OK` shows that a TLS ping reached the receiver. `STATUS:CMO1_RETRY` includes an error and retry interval if the connection fails.
