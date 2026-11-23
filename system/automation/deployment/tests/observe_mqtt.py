#!/usr/bin/env python3
"""Observe live cry messages inside the existing Home Assistant container."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import uuid

import paho.mqtt.client as mqtt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=120)
    args = parser.parse_args()
    entries = json.loads(Path("/config/.storage/core.config_entries").read_text())["data"]["entries"]
    configurations = [entry["data"] for entry in entries if entry["domain"] == "mqtt"]
    if len(configurations) != 1:
        raise RuntimeError("Expected one configured MQTT integration")
    config = configurations[0]
    if config.get("transport", "tcp") != "tcp" or config.get("broker") != "mosquitto":
        raise RuntimeError("This observer expects the Compose stack's internal Mosquitto broker")
    ready = threading.Event()
    errors = []

    def emit(**item):
        print(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), **item}), flush=True)

    def on_connect(client, userdata, flags, reason, properties):
        if reason != 0:
            errors.append(str(reason))
            ready.set()
            return
        client.subscribe([(topic, 1) for topic in (
            "+/v1/cry/events", "+/v1/cry/state", "+/v1/notifications/pending/+",
        )])

    def on_subscribe(client, userdata, mid, reasons, properties):
        if any(reason.is_failure for reason in reasons):
            errors.append("MQTT subscription was rejected")
        emit(kind="subscribed", qos=[reason.value for reason in reasons])
        ready.set()

    def on_message(client, userdata, message):
        payload = json.loads(message.payload) if message.payload else None
        emit(kind="message", topic=message.topic, qos=message.qos, retain=message.retain, payload=payload)

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="acoustic-e2e-" + uuid.uuid4().hex[:12])
    client.username_pw_set(config["username"], config["password"])
    client.on_connect, client.on_subscribe, client.on_message = on_connect, on_subscribe, on_message
    try:
        client.connect(config["broker"], int(config.get("port", 1883)), 30)
        client.loop_start()
        if not ready.wait(10) or errors:
            raise RuntimeError("MQTT observer did not become ready: " + repr(errors))
        threading.Event().wait(args.duration)
    finally:
        client.disconnect()
        client.loop_stop()
        emit(kind="observer_stopped")


if __name__ == "__main__":
    main()
