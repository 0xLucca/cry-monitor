#!/usr/bin/env python3
"""Durable cry-episode grouping and MQTT publication for the Pi receiver."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

LOGGER = logging.getLogger("cry_event_service")
EVENT_TOPIC = "nursery/v1/cry/events"
STATE_TOPIC = "nursery/v1/cry/state"
AVAILABILITY_TOPIC = "nursery/v1/system/raspberry-pi-01/availability"
NOTIFICATION_PENDING_PREFIX = "nursery/v1/notifications/pending"
NOTIFICATION_ACK_PREFIX = "nursery/v1/notifications/ack"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def json_text(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


class EventStore:
    """SQLite-backed event lifecycle and transactional MQTT outbox."""

    def __init__(
        self,
        database_path: Path,
        *,
        episode_gap_seconds: float = 15.0,
        room_id: str = "nursery",
        sensor_node: str = "nursery-esp32-01",
        processing_node: str = "raspberry-pi-01",
    ) -> None:
        self.database_path = database_path
        self.episode_gap = timedelta(seconds=episode_gap_seconds)
        self.room_id = room_id
        self.sensor_node = sensor_node
        self.processing_node = processing_node
        self.outbox_ready = threading.Event()
        self._outbox_generation = 0
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(
            database_path, timeout=30.0, check_same_thread=False
        )
        self._connection.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA foreign_keys=ON")
        self._create_schema()
        self._migrate_clip_metadata()
        self.expire_events(utc_now())

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        """Wake publication only after newly queued messages are durable."""
        with self._lock:
            generation = self._outbox_generation
            with self._connection:
                yield
            if self._outbox_generation != generation:
                self.outbox_ready.set()

    def _create_schema(self) -> None:
        with self._connection:
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    state TEXT NOT NULL CHECK (state IN ('confirmed','active','ended')),
                    revision INTEGER NOT NULL,
                    started_at TEXT NOT NULL,
                    confirmed_at TEXT NOT NULL,
                    last_confirmation_at TEXT NOT NULL,
                    ended_at TEXT,
                    clip_count INTEGER NOT NULL,
                    maximum_detector_score REAL NOT NULL,
                    probable_type TEXT,
                    type_confidence REAL,
                    type_accepted INTEGER,
                    type_candidate TEXT,
                    detector_score REAL,
                    detector_threshold REAL,
                    detector_model_version TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS clips (
                    clip_id TEXT PRIMARY KEY
                );

                CREATE TABLE IF NOT EXISTS event_transitions (
                    event_id TEXT NOT NULL REFERENCES events(event_id),
                    revision INTEGER NOT NULL,
                    previous_state TEXT,
                    new_state TEXT NOT NULL,
                    transitioned_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (event_id, revision)
                );

                CREATE TABLE IF NOT EXISTS mqtt_outbox (
                    outbox_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL,
                    qos INTEGER NOT NULL,
                    retain INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    event_id TEXT,
                    revision INTEGER,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    published_at TEXT,
                    last_error TEXT
                );

                CREATE TABLE IF NOT EXISTS notification_deliveries (
                    event_id TEXT PRIMARY KEY REFERENCES events(event_id),
                    acknowledged_at TEXT NOT NULL,
                    acknowledgement_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_events_open
                    ON events(state, last_confirmation_at);
                CREATE INDEX IF NOT EXISTS idx_outbox_pending
                    ON mqtt_outbox(published_at, outbox_id);
                """
            )

    def _migrate_clip_metadata(self) -> None:
        """Replace legacy per-clip diagnostics with episode summaries and IDs."""
        columns = {
            row["name"] for row in self._connection.execute("PRAGMA table_info(clips)")
        }
        if "inference_record_json" not in columns:
            return
        with self._connection:
            self._connection.execute("BEGIN")
            for name, kind in (
                ("type_candidate", "TEXT"),
                ("detector_score", "REAL"),
                ("detector_threshold", "REAL"),
                ("detector_model_version", "TEXT"),
            ):
                self._connection.execute(f"ALTER TABLE events ADD COLUMN {name} {kind}")
            self._connection.execute(
                "CREATE INDEX idx_legacy_clips_event_received ON clips(event_id, received_at)"
            )
            for event in self._connection.execute("SELECT event_id FROM events").fetchall():
                latest = self._connection.execute(
                    "SELECT * FROM clips WHERE event_id=? "
                    "ORDER BY received_at DESC, rowid DESC LIMIT 1",
                    (event["event_id"],),
                ).fetchone()
                initial = self._connection.execute(
                    "SELECT type_result_json FROM clips WHERE event_id=? "
                    "ORDER BY received_at, rowid LIMIT 1",
                    (event["event_id"],),
                ).fetchone()
                if latest is None:
                    continue
                inference = json.loads(latest["inference_record_json"])
                type_result = json.loads(initial["type_result_json"]) if initial else None
                model = inference.get("model_path")
                self._connection.execute(
                    "UPDATE events SET type_candidate=?, detector_score=?, "
                    "detector_threshold=?, detector_model_version=? WHERE event_id=?",
                    (
                        type_result.get("candidate_label") if type_result else None,
                        latest["detector_score"], latest["detector_threshold"],
                        Path(model).stem if model else None, event["event_id"],
                    ),
                )
            self._connection.execute("CREATE TABLE clip_receipts (clip_id TEXT PRIMARY KEY)")
            self._connection.execute("INSERT INTO clip_receipts SELECT clip_id FROM clips")
            self._connection.execute("DROP TABLE clips")
            self._connection.execute("ALTER TABLE clip_receipts RENAME TO clips")

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def _open_event(self) -> sqlite3.Row | None:
        return self._connection.execute(
            """
            SELECT * FROM events
            WHERE state IN ('confirmed', 'active')
            ORDER BY last_confirmation_at DESC LIMIT 1
            """
        ).fetchone()

    def needs_initial_type_classification(self, received_at: datetime) -> bool:
        """Return whether a confirmed clip would start a new cry episode.

        Cry type represents the initial Dunstan-style pre-cry pattern. Once an
        episode is open, later confirmed clips extend its lifetime but must not
        be classified again or replace its initial type estimate.
        """
        with self._transaction():
            self._expire_locked(received_at)
            return self._open_event() is None

    def handle_inference(self, record: dict[str, Any]) -> dict[str, Any] | None:
        """Persist an episode update and a retry receipt, never the full inference."""
        received_at = parse_timestamp(record["received_at_utc"])
        detector = record["raspberry_detector"]
        is_cry = bool(detector["cry_detected"])
        clip_id = record.get("clip_id") or f"clip-{uuid.uuid4()}"

        with self._transaction():
            if self.has_clip(clip_id):
                return None
            self._expire_locked(received_at)
            event = self._open_event() if is_cry else None
            event_id: str | None = None
            transition: dict[str, Any] | None = None
            transition_state: str | None = None
            previous_state: str | None = None

            if is_cry and event is None:
                event_id = self._new_event_id(received_at)
                now_text = received_at.isoformat()
                type_fields = self._type_fields(record.get("cry_type_classifier"))
                self._connection.execute(
                    """
                    INSERT INTO events (
                        event_id, state, revision, started_at, confirmed_at,
                        last_confirmation_at, clip_count, maximum_detector_score,
                        probable_type, type_confidence, type_accepted, type_candidate,
                        created_at, updated_at
                    ) VALUES (?, 'confirmed', 1, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event_id,
                        now_text,
                        now_text,
                        now_text,
                        float(detector["score"]),
                        *type_fields,
                        now_text,
                        now_text,
                    ),
                )
                transition_state = "confirmed"
            elif is_cry and event is not None:
                event_id = str(event["event_id"])
                revision = int(event["revision"]) + 1
                self._connection.execute(
                    """
                    UPDATE events SET state='active', revision=?,
                        last_confirmation_at=?, clip_count=clip_count+1,
                        maximum_detector_score=MAX(maximum_detector_score, ?),
                        updated_at=? WHERE event_id=?
                    """,
                    (
                        revision,
                        received_at.isoformat(),
                        float(detector["score"]),
                        received_at.isoformat(),
                        event_id,
                    ),
                )
                previous_state = str(event["state"])
                transition_state = "active"

            self._connection.execute("INSERT INTO clips (clip_id) VALUES (?)", (clip_id,))
            if event_id is not None and transition_state is not None:
                model = record.get("model_path")
                self._connection.execute(
                    "UPDATE events SET detector_score=?, detector_threshold=?, "
                    "detector_model_version=? WHERE event_id=?",
                    (
                        float(detector["score"]), float(detector["threshold"]),
                        Path(model).stem if model else None, event_id,
                    ),
                )
                transition = self._publish_transition_locked(
                    event_id,
                    previous_state=previous_state,
                    state=transition_state,
                    at=received_at,
                )
            return transition

    def expire_events(self, now: datetime | None = None) -> list[dict[str, Any]]:
        with self._transaction():
            return self._expire_locked(now or utc_now())

    def _expire_locked(self, now: datetime) -> list[dict[str, Any]]:
        transitions: list[dict[str, Any]] = []
        rows = self._connection.execute(
            "SELECT * FROM events WHERE state IN ('confirmed','active')"
        ).fetchall()
        for event in rows:
            last = parse_timestamp(str(event["last_confirmation_at"]))
            if now - last < self.episode_gap:
                continue
            revision = int(event["revision"]) + 1
            ended_at = last + self.episode_gap
            self._connection.execute(
                """
                UPDATE events SET state='ended', revision=?, ended_at=?, updated_at=?
                WHERE event_id=?
                """,
                (revision, ended_at.isoformat(), now.isoformat(), event["event_id"]),
            )
            transitions.append(
                self._publish_transition_locked(
                    str(event["event_id"]),
                    previous_state=str(event["state"]),
                    state="ended",
                    at=ended_at,
                )
            )
        return transitions

    def _new_event_id(self, received_at: datetime) -> str:
        return f"cry-{received_at.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"

    @staticmethod
    def _type_fields(result: dict[str, Any] | None) -> tuple[Any, Any, Any, Any]:
        if result is None:
            return (None, None, None, None)
        return (
            str(result.get("label", "unknown")),
            float(result.get("confidence", 0.0)),
            int(bool(result.get("accepted", False))),
            result.get("candidate_label"),
        )

    def _event_payload(self, event_id: str) -> dict[str, Any]:
        event = self._connection.execute(
            "SELECT * FROM events WHERE event_id=?", (event_id,)
        ).fetchone()
        if event is None:
            raise RuntimeError(f"Missing event {event_id}")
        duration_end = (
            parse_timestamp(str(event["ended_at"]))
            if event["ended_at"]
            else parse_timestamp(str(event["last_confirmation_at"]))
        )
        duration = duration_end - parse_timestamp(str(event["started_at"]))
        cry_type: dict[str, Any] = {
            "label": event["probable_type"] or "unknown",
            "candidate_label": event["type_candidate"],
            "confidence": event["type_confidence"],
            "accepted": bool(event["type_accepted"]),
            "informational": True,
            "model_version": "efficientat-mn10-type-v1",
        }
        return {
            "schema_version": 1,
            "event_id": event_id,
            "revision": int(event["revision"]),
            "state": str(event["state"]),
            "started_at": str(event["started_at"]),
            "confirmed_at": str(event["confirmed_at"]),
            "ended_at": event["ended_at"],
            "duration_s": max(0.0, duration.total_seconds()),
            "clip_count": int(event["clip_count"]),
            "room_id": self.room_id,
            "sensor_node": self.sensor_node,
            "processing_node": self.processing_node,
            "detector": {
                "score": float(
                    event["detector_score"] if event["detector_score"] is not None
                    else event["maximum_detector_score"]
                ),
                "maximum_score": float(event["maximum_detector_score"]),
                "threshold": event["detector_threshold"],
                "model_version": event["detector_model_version"],
            },
            "cry_type": cry_type,
            "audio_available": False,
        }

    def _publish_transition_locked(
        self,
        event_id: str,
        *,
        previous_state: str | None,
        state: str,
        at: datetime,
    ) -> dict[str, Any]:
        payload = self._event_payload(event_id)
        payload_text = json_text(payload)
        self._connection.execute(
            """
            INSERT INTO event_transitions (
                event_id, revision, previous_state, new_state,
                transitioned_at, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                payload["revision"],
                previous_state,
                state,
                at.isoformat(),
                payload_text,
            ),
        )
        self._queue_locked(
            EVENT_TOPIC,
            payload,
            qos=1,
            retain=False,
            event_id=event_id,
            revision=int(payload["revision"]),
        )
        if state == "confirmed" and int(payload["revision"]) == 1:
            self._queue_locked(
                f"{NOTIFICATION_PENDING_PREFIX}/{event_id}",
                payload,
                qos=1,
                retain=True,
                event_id=event_id,
                revision=1,
            )
        state_payload = {
            "schema_version": 1,
            "state": "idle" if state == "ended" else "crying",
            "event_id": None if state == "ended" else event_id,
            "updated_at": at.isoformat(),
        }
        self._queue_locked(
            STATE_TOPIC,
            state_payload,
            qos=1,
            retain=True,
            event_id=event_id,
            revision=int(payload["revision"]),
        )
        return payload

    def _queue_locked(
        self,
        topic: str,
        payload: dict[str, Any],
        *,
        qos: int,
        retain: bool,
        event_id: str | None,
        revision: int | None,
    ) -> None:
        self._queue_raw_locked(
            topic,
            json_text(payload),
            qos=qos,
            retain=retain,
            event_id=event_id,
            revision=revision,
        )

    def _queue_raw_locked(
        self,
        topic: str,
        payload: str,
        *,
        qos: int,
        retain: bool,
        event_id: str | None,
        revision: int | None,
    ) -> None:
        self._connection.execute(
            """
            INSERT INTO mqtt_outbox (
                topic, qos, retain, payload_json, event_id, revision, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                topic,
                qos,
                int(retain),
                payload,
                event_id,
                revision,
                utc_now().isoformat(),
            ),
        )
        self._outbox_generation += 1

    def has_clip(self, clip_id: str) -> bool:
        with self._lock:
            return self._connection.execute(
                "SELECT 1 FROM clips WHERE clip_id=?", (clip_id,)
            ).fetchone() is not None

    def acknowledge_notification(
        self, event_id: str, acknowledgement: dict[str, Any]
    ) -> bool:
        """Persist a Home Assistant delivery acknowledgment and clear its queue."""
        if (
            acknowledgement.get("schema_version") != 1
            or acknowledgement.get("event_id") != event_id
            or acknowledgement.get("status") != "delivered"
        ):
            LOGGER.warning("Ignoring invalid notification acknowledgment for %s", event_id)
            return False
        with self._transaction():
            event = self._connection.execute(
                "SELECT 1 FROM events WHERE event_id=?", (event_id,)
            ).fetchone()
            if event is None:
                LOGGER.warning("Ignoring notification acknowledgment for %s", event_id)
                return False
            existing = self._connection.execute(
                "SELECT 1 FROM notification_deliveries WHERE event_id=?", (event_id,)
            ).fetchone()
            if existing is not None:
                return False
            self._connection.execute(
                """
                INSERT INTO notification_deliveries (
                    event_id, acknowledged_at, acknowledgement_json
                ) VALUES (?, ?, ?)
                """,
                (event_id, utc_now().isoformat(), json_text({
                    "schema_version": 1, "event_id": event_id, "status": "delivered",
                })),
            )
            self._queue_raw_locked(
                f"{NOTIFICATION_PENDING_PREFIX}/{event_id}",
                "",
                qos=1,
                retain=True,
                event_id=event_id,
                revision=None,
            )
            self._queue_raw_locked(
                f"{NOTIFICATION_ACK_PREFIX}/{event_id}",
                "",
                qos=1,
                retain=True,
                event_id=event_id,
                revision=None,
            )
            return True

    def pending_messages(self, limit: int = 20) -> list[sqlite3.Row]:
        with self._lock:
            return self._connection.execute(
                """
                SELECT * FROM mqtt_outbox WHERE published_at IS NULL
                ORDER BY outbox_id LIMIT ?
                """,
                (limit,),
            ).fetchall()

    def mark_published(self, outbox_id: int) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                """
                UPDATE mqtt_outbox SET published_at=?, attempts=attempts+1,
                    last_error=NULL WHERE outbox_id=?
                """,
                (utc_now().isoformat(), outbox_id),
            )

    def mark_failed(self, outbox_id: int, error: str) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                """
                UPDATE mqtt_outbox SET attempts=attempts+1, last_error=?
                WHERE outbox_id=?
                """,
                (error[:500], outbox_id),
            )


class MqttOutboxWorker:
    """Publish persisted outbox records through an authenticated MQTT client."""

    def __init__(
        self,
        store: EventStore,
        *,
        host: str,
        port: int,
        username: str,
        password: str,
        processing_node: str = "raspberry-pi-01",
    ) -> None:
        try:
            import paho.mqtt.client as mqtt
        except ImportError as exc:
            raise RuntimeError(
                "paho-mqtt is required when the event service is enabled"
            ) from exc
        self.store = store
        self.host = host
        self.port = port
        self._mqtt = mqtt
        self._connected = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"cry-event-{processing_node}",
            protocol=mqtt.MQTTv311,
        )
        self.client.username_pw_set(username, password)
        self.client.will_set(
            AVAILABILITY_TOPIC,
            payload=json_text({"state": "offline", "node_id": processing_node}),
            qos=1,
            retain=True,
        )
        self.client.reconnect_delay_set(min_delay=1, max_delay=30)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.processing_node = processing_node

    def _on_connect(
        self,
        client: Any,
        userdata: Any,
        flags: Any,
        reason: Any,
        properties: Any,
    ) -> None:
        if reason == 0:
            self._connected.set()
            client.subscribe(f"{NOTIFICATION_ACK_PREFIX}/+", qos=1)
            client.publish(
                AVAILABILITY_TOPIC,
                json_text({"state": "online", "node_id": self.processing_node}),
                qos=1,
                retain=True,
            )
            self.store.outbox_ready.set()
            LOGGER.info("Connected to MQTT broker %s:%d", self.host, self.port)
        else:
            LOGGER.error("MQTT connection rejected: %s", reason)

    def _on_disconnect(
        self,
        client: Any,
        userdata: Any,
        flags: Any,
        reason: Any,
        properties: Any,
    ) -> None:
        self._connected.clear()
        if not self._stop.is_set():
            LOGGER.warning("MQTT disconnected: %s", reason)

    def _on_message(self, client: Any, userdata: Any, message: Any) -> None:
        prefix = f"{NOTIFICATION_ACK_PREFIX}/"
        if not message.topic.startswith(prefix) or not message.payload:
            return
        event_id = message.topic[len(prefix) :]
        try:
            acknowledgement = json.loads(message.payload.decode("utf-8"))
            if not isinstance(acknowledgement, dict):
                raise ValueError("acknowledgment payload must be an object")
            if acknowledgement.get("event_id") != event_id:
                raise ValueError("acknowledgment event ID does not match its topic")
            if self.store.acknowledge_notification(event_id, acknowledgement):
                LOGGER.info("Notification acknowledged event_id=%s", event_id)
        except Exception as exc:
            LOGGER.warning("Invalid notification acknowledgment: %s", exc)

    def start(self) -> None:
        self.client.connect_async(self.host, self.port, keepalive=30)
        self.client.loop_start()
        self.store.outbox_ready.set()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.store.outbox_ready.set()
        self._thread.join(timeout=5.0)
        if self._connected.is_set():
            self.client.publish(
                AVAILABILITY_TOPIC,
                json_text({"state": "offline", "node_id": self.processing_node}),
                qos=1,
                retain=True,
            ).wait_for_publish(timeout=2.0)
        self.client.disconnect()
        self.client.loop_stop()

    def _run(self) -> None:
        while not self._stop.is_set():
            # Clear before reading the database: a concurrent commit is either
            # visible to this drain or leaves a signal for the next iteration.
            # The timeout remains for episode expiry and recovery, not normal
            # notification scheduling.
            self.store.outbox_ready.wait(timeout=1.0)
            self.store.outbox_ready.clear()
            if self._stop.is_set():
                break
            for transition in self.store.expire_events():
                LOGGER.info(
                    "Ended cry episode event_id=%s revision=%s",
                    transition["event_id"],
                    transition["revision"],
                )
            if not self._connected.is_set():
                continue
            if not self._drain_pending():
                # Keep a bounded backoff on failure even if new clips arrive.
                self._stop.wait(1.0)

    def _drain_pending(self) -> bool:
        while not self._stop.is_set() and self._connected.is_set():
            messages = self.store.pending_messages()
            if not messages:
                break
            for message in messages:
                if self._stop.is_set() or not self._connected.is_set():
                    return True
                try:
                    info = self.client.publish(
                        str(message["topic"]),
                        str(message["payload_json"]),
                        qos=int(message["qos"]),
                        retain=bool(message["retain"]),
                    )
                    info.wait_for_publish(timeout=5.0)
                    if not info.is_published():
                        raise RuntimeError("MQTT publish was not acknowledged")
                    self.store.mark_published(int(message["outbox_id"]))
                except Exception as exc:
                    self.store.mark_failed(int(message["outbox_id"]), str(exc))
                    LOGGER.warning("MQTT outbox publish failed: %s", exc)
                    return False
        return True


def mqtt_credentials_from_environment() -> tuple[str, str]:
    def credential(name: str) -> str:
        direct_value = os.environ.get(name, "")
        file_name = os.environ.get(f"{name}_FILE", "")
        if direct_value and file_name:
            raise RuntimeError(f"Configure only one of {name} or {name}_FILE")
        if file_name:
            try:
                return Path(file_name).read_text(encoding="utf-8").strip()
            except OSError as exc:
                raise RuntimeError(f"Failed to read {name}_FILE: {file_name}") from exc
        return direct_value

    username = credential("CRY_MQTT_USERNAME")
    password = credential("CRY_MQTT_PASSWORD")
    if not username or not password:
        raise RuntimeError(
            "CRY_MQTT_USERNAME and CRY_MQTT_PASSWORD must be configured "
            "directly or through their _FILE variants"
        )
    return username, password
