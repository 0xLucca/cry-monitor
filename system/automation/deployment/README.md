# Raspberry Pi receiver

Use a 64-bit Raspberry Pi OS host with Docker Engine and Docker Compose. From `system/automation/deployment`, copy `.env.example` to `.env` and choose the LAN interface, published ports, and persistent directories for this installation. Configure the sensor and receiver on the same LAN.

For the HTTPS gateway, put the certificate chain in `cert.pem` and its private key in `key.pem` under `HOME_ASSISTANT_TLS_DIR`. Choose a certificate for the hostname clients use.

```sh
docker compose config --quiet
docker compose up -d --build
docker compose ps
```

The initializer creates the credentials and state for the stack. Preserve the mounted data and secrets on restart. Use the supplied Home Assistant automations with the configured MQTT broker.

Generate a single-use receiver pairing code with `docker compose exec -T tls-gateway python3 /opt/pairing.py new-code`. Join `SensorNode-Setup-XXXX` with the setup password `sensornode-setup`. Open `http://192.168.4.1` on that network and enter the household Wi-Fi credentials and the pairing code. Leave the receiver running during enrollment.
