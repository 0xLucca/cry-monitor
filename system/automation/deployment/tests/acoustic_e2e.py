#!/usr/bin/env python3
"""Exercise the physical speaker -> ESP32 -> Pi -> MQTT path and save evidence."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading
import time

import serial

HERE = Path(__file__).resolve().parent

DATABASE = r'''
import json, sqlite3, sys
since = sys.argv[1]
db = sqlite3.connect("file:/var/lib/cry-monitor/events.sqlite3?mode=ro", uri=True)
db.row_factory = sqlite3.Row
result = {"open_events": [dict(r) for r in db.execute("SELECT event_id, state FROM events WHERE state IN ('confirmed','active')")]}
for name, column in (("events", "started_at"), ("event_transitions", "transitioned_at"),
                     ("mqtt_outbox", "created_at"), ("notification_deliveries", "acknowledged_at")):
    result[name] = [dict(r) for r in db.execute(f"SELECT * FROM {name} WHERE {column} >= ?", (since,))]
result["pending_outbox_total"] = db.execute("SELECT count(*) FROM mqtt_outbox WHERE published_at IS NULL").fetchone()[0]
db.close()
print(json.dumps(result))
'''


def utc():
    return datetime.now(timezone.utc).isoformat()


def records(path):
    if not path.exists():
        return []
    result = []
    for line in path.read_text().splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            # A running writer may not have finished its final line yet.
            continue
    return result


class InactiveSerial(serial.Serial):
    def _update_rts_state(self):
        if self._rts_state:
            raise RuntimeError("The test must never assert RTS")
        super()._update_rts_state()

    def _update_dtr_state(self):
        if self._dtr_state:
            raise RuntimeError("The test must never assert DTR")
        super()._update_dtr_state()


def capture_serial(port, path, stop, errors):
    pending = b""
    try:
        with path.open("x", encoding="utf-8") as output:
            def record(line):
                output.write(json.dumps({"utc": utc(), "line": line}) + "\n")
                output.flush()
            record("Serial monitor opened with RTS=0 and DTR=0. No commands are sent.")
            while not stop.is_set():
                pending += port.read(port.in_waiting or 1)
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    record(line.decode("utf-8", errors="replace").rstrip("\r"))
            if pending:
                record(pending.decode("utf-8", errors="replace"))
    except Exception as exc:
        errors.append(str(exc))


def evaluate(output, database, logs, sensor_ip, sensor_node):
    playback = records(output / "playback.jsonl")[-1]
    start, end = playback["start_utc"], playback["end_utc"]
    serial_rows = [r for r in records(output / "esp32.jsonl") if r["utc"] >= start]
    triggers = {}
    uploads = {}
    for row in serial_rows:
        for stage, destination in (("TRIGGER_VALID", triggers), ("UPLOAD_DONE", uploads)):
            match = re.search(rf"STAGE={stage} SEQUENCE=(\d+)", row["line"])
            if match:
                destination[match[1]] = row["utc"]
    completed = sorted(set(triggers) & set(uploads), key=int)
    live_events = [row for row in records(output / "mqtt.jsonl")
                   if row.get("kind") == "message" and not row.get("retain")
                   and row.get("topic", "").endswith("/v1/cry/events")
                   and (row.get("payload") or {}).get("state") == "confirmed"
                   and row["payload"].get("sensor_node") == sensor_node
                   and start <= row["payload"].get("started_at", "") <= end]
    event_ids = {row["payload"]["event_id"] for row in live_events}
    published = [row for row in database["mqtt_outbox"] if row["event_id"] in event_ids
                 and row["topic"].endswith("/v1/cry/events") and row["revision"] == 1
                 and row["published_at"] is not None and row["qos"] == 1]
    acknowledged = [row for row in database["notification_deliveries"] if row["event_id"] in event_ids]
    connections = []
    for line in logs["tls-gateway"].splitlines():
        match = re.search(r"LOG\d+\[(\d+)\]: Service \[cry-monitor\] accepted connection from "
                          + re.escape(sensor_ip) + r":", line)
        if match:
            connections.append(match[1])
    tls_completed = [connection for connection in connections
                     if re.search(r"LOG\d+\[" + connection + r"\]: Key configured for PSK identity", logs["tls-gateway"])
                     and re.search(r"LOG\d+\[" + connection + r"\]: Connection closed: 4 byte\(s\) sent to TLS, 160036 byte\(s\) sent to socket", logs["tls-gateway"])]
    checks = {
        "playback_completed": playback.get("completed", False) and not playback.get("underflowed", True),
        "headphone_routing_preserved": playback["default_output_unchanged"],
        "speaker_settings_restored": abs(playback["restored_speaker_volume"] - playback["original_speaker_volume"]) < 1e-5
                                     and playback["restored_speaker_muted"] == playback["original_speaker_muted"],
        "esp32_detected_and_uploaded": bool(completed),
        "physical_sensor_tls_transfer_and_ack": bool(tls_completed),
        "pi_confirmed_same_event": bool(event_ids) and all(
            f"event_id={event_id} state=confirmed revision=1" in logs["receiver"] for event_id in event_ids),
        "fresh_mqtt_event_received": bool(live_events) and all(row["qos"] == 1 for row in live_events),
        "mqtt_publish_acknowledged": bool(event_ids) and event_ids <= {row["event_id"] for row in published},
        "episode_returned_to_idle": bool(event_ids) and event_ids <= {
            row["event_id"] for row in database["events"] if row["state"] == "ended"},
    }
    events = [{"event_id": row["payload"]["event_id"], "mqtt_received_utc": row["utc"],
               "playback_to_mqtt_seconds": (datetime.fromisoformat(row["utc"]) - datetime.fromisoformat(start)).total_seconds(),
               "detector": row["payload"]["detector"], "cry_type": row["payload"]["cry_type"]}
              for row in live_events]
    return {"passed": all(checks.values()), "checks": checks, "playback": playback,
            "completed_esp32_sequences": completed, "triggers_utc": triggers, "uploads_utc": uploads,
            "events": events, "homeassistant_acknowledged_event_ids": [r["event_id"] for r in acknowledged],
            "pending_outbox_total": database["pending_outbox_total"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--host", required=True, help="Configured SSH alias for the Pi")
    parser.add_argument("--ssh-option", action="append", default=[])
    parser.add_argument("--port", required=True, help="ESP32 serial device")
    parser.add_argument("--sensor-ip", required=True)
    parser.add_argument("--sensor-node", default="nursery-esp32-01")
    parser.add_argument("--project", default="cry-monitor", help="Compose project prefix")
    parser.add_argument("--device", required=True)
    parser.add_argument("--speaker-volume", type=float, default=0.55)
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--settle-seconds", type=float, default=25)
    parser.add_argument("--output", type=Path, required=True, help="New evidence directory")
    args = parser.parse_args()
    if not args.audio.is_file() or args.settle_seconds < 20:
        parser.error("Provide an existing WAV and allow at least 20 seconds after playback")
    args.output.mkdir(parents=True, exist_ok=False)
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=8"]
    for option in args.ssh_option:
        ssh += ["-o", option]
    ssh.append(args.host)

    def remote(command, source=None):
        return subprocess.run(ssh + [shlex.join(command)], input=source, text=True,
                              capture_output=True, check=True, timeout=30).stdout

    def snapshot(since):
        return json.loads(remote(["docker", "exec", "-i", args.project + "-receiver-1", "python", "-", since], DATABASE))

    initial = snapshot(utc())
    (args.output / "before.json").write_text(json.dumps(initial, indent=2) + "\n")
    if initial["open_events"]:
        raise RuntimeError("Wait for the existing cry episode to end, then use a new output directory")
    port = InactiveSerial(port=None, baudrate=115200, timeout=0.2, rtscts=False, dsrdtr=False)
    port.rts = False
    port.dtr = False
    port.port = args.port
    stop = threading.Event()
    serial_errors = []
    capture = None
    observer = None
    observer_output = (args.output / "mqtt.jsonl").open("x")
    observer_errors = (args.output / "mqtt-stderr.log").open("x")
    try:
        port.open()
        capture = threading.Thread(target=capture_serial, args=(port, args.output / "esp32.jsonl", stop, serial_errors))
        capture.start()
        import wave
        with wave.open(str(args.audio)) as wav:
            duration = wav.getnframes() / wav.getframerate()
        observer_duration = duration + args.settle_seconds + 12
        command = ["docker", "exec", "-i", args.project + "-homeassistant-1", "python3", "-u", "-",
                   "--duration", str(observer_duration)]
        with (HERE / "observe_mqtt.py").open() as source:
            observer = subprocess.Popen(ssh + [shlex.join(command)], stdin=source,
                                        stdout=observer_output, stderr=observer_errors)
        deadline = time.monotonic() + 12
        while not any(r.get("kind") == "subscribed" and r.get("qos") == [1, 1, 1]
                      for r in records(args.output / "mqtt.jsonl")):
            if observer.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("MQTT subscription failed. See mqtt-stderr.log")
            time.sleep(0.1)
        # Drain old serial output before defining the playback observation window.
        time.sleep(2)
        if serial_errors:
            raise RuntimeError("Serial capture failed: " + repr(serial_errors))
        with (args.output / "playback.log").open("x") as log:
            subprocess.run([sys.executable, str(HERE / "acoustic_playback.py"), str(args.audio.resolve()),
                            "--device", args.device, "--speaker-volume", str(args.speaker_volume),
                            "--gain", str(args.gain), "--output", str(args.output / "playback.jsonl")],
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=duration + 20)
        print("Playback completed. Waiting for the cry episode to end.", flush=True)
        time.sleep(args.settle_seconds)
        start = records(args.output / "playback.jsonl")[-1]["start_utc"]
        evidence = snapshot(start)
        (args.output / "pi.json").write_text(json.dumps(evidence, indent=2) + "\n")
        logs = {}
        for service in ("receiver", "tls-gateway", "homeassistant"):
            result = subprocess.run(ssh + [shlex.join(["docker", "logs", "--timestamps", "--since", start,
                                    args.project + "-" + service + "-1"])],
                                    capture_output=True, text=True, check=True, timeout=30)
            logs[service] = result.stdout + result.stderr
            (args.output / (service + ".log")).write_text(logs[service])
        stop.set()
        capture.join(timeout=2)
        report = evaluate(args.output, evidence, logs, args.sensor_ip, args.sensor_node)
        report["checks"]["serial_capture_completed"] = not serial_errors and not capture.is_alive()
        report["passed"] = all(report["checks"].values())
        (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1
    finally:
        stop.set()
        if capture is not None:
            capture.join(timeout=2)
        port.close()
        if observer is not None:
            try:
                observer.wait(timeout=15)
            except subprocess.TimeoutExpired:
                observer.terminate()
                try:
                    observer.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    observer.kill()
                    observer.wait()
        observer_output.close()
        observer_errors.close()


if __name__ == "__main__":
    sys.exit(main())
