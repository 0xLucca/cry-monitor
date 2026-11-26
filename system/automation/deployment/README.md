# Linux receiver and Home Assistant

The receiver listens for clips from the ESP32-S3, runs the cry detector and sends confirmed events to Home Assistant. The Compose stack starts the receiver, its MQTT broker and Home Assistant together.

## Prepare the Linux computer

Use a 64-bit Linux computer with an x86-64 or ARM64 processor. The examples use Ubuntu.

1. Connect the computer to the same local network the ESP32 will use. Find its LAN address with `ip -br -4 address` and use it in place of `192.168.1.10` in this guide.
2. Install Docker Engine with the Compose and Buildx plugins. If Docker reports a permissions error, run the Docker commands with `sudo`. [Install Docker Engine on Ubuntu](https://docs.docker.com/engine/install/ubuntu/).
3. Clone the repository on the Linux computer. Replace `REPOSITORY_URL` with your Git URL or Git bundle path.

   ```sh
   sudo apt update
   sudo apt install -y git
   git clone REPOSITORY_URL cry-monitor
   cd cry-monitor/system/automation/deployment
   ```

## Start the stack

Run this from `system/automation/deployment`.

```sh
docker compose up --build --wait
```

The first build may take several minutes. The receiver generates the one-use pairing code automatically. [Wire and flash the ESP32](../../sensor-node/README.md), then [choose Wi-Fi and pair it](../../sensor-node/README.md#enroll-the-sensor).

## Configure Home Assistant

1. Open `http://192.168.1.10:8123` using the Linux computer's LAN address and create your Home Assistant account.
2. In **Settings → Devices & services**, select **Add integration** and choose **MQTT**. Set the broker to `mosquitto` and the port to `1883`. Use the username and password generated during startup. Read them on the Linux computer from `system/automation/deployment`.

   ```sh
   sudo cat ./data/secrets/homeassistant-mqtt.username
   sudo cat ./data/secrets/homeassistant-mqtt.password
   ```

3. Open the Home Assistant Companion app on your phone. Choose **Enter address manually** if needed and enter the same HTTP address. Sign in and allow notifications. In Home Assistant, find the phone's `notify.mobile_app_…` action under **Developer tools → Actions**. [Companion app setup](https://companion.home-assistant.io/docs/getting_started/).
4. Copy the [automation template](home_assistant_automations.yaml) and open both configuration files for editing.

   ```sh
   sudo cp home_assistant_automations.yaml data/homeassistant/cry_monitor_automations.yaml
   sudoedit data/homeassistant/cry_monitor_automations.yaml
   sudoedit data/homeassistant/configuration.yaml
   ```

   In `cry_monitor_automations.yaml`, replace `notify.mobile_app_your_phone` with the action from step 3. To alert additional phones, add one notification action for each phone above `mqtt.publish`. Add this line to `configuration.yaml` without indentation.

   ```yaml
   automation cry_monitor: !include cry_monitor_automations.yaml
   ```

5. Check the configuration. If the check succeeds, restart Home Assistant.

   ```sh
   docker compose exec -T homeassistant python -m homeassistant --script check_config --config /config &&
     docker compose restart homeassistant
   ```

## Verify the complete path

1. In the MQTT integration's **Configure** screen, enter `nursery/v1/cry/events` under **Listen to a topic** and select **Start listening**.
2. Play a locally recorded or licensed sample with 12 to 20 seconds of clear crying near the sensor.
3. Check that Home Assistant shows an event with `"state":"confirmed"` and each configured phone gets an alert.

If no event appears, check `docker compose logs receiver tls-gateway` and the [ESP32 serial output](../../sensor-node/README.md#flash-and-verify). If an event arrives without an alert, check the phone action and the Home Assistant automation trace.

You can also [run the automated acoustic test from a Mac](tests/README.md).
