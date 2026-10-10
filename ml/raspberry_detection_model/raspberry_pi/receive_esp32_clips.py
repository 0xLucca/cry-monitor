#!/usr/bin/env python3
"""Receive ESP32 trigger clips and classify them with the EfficientAT detector."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# Disable ONNX telemetry before importing its runtime or initializing any session.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

from cry_event_service import (
    EventStore,
    MqttOutboxWorker,
    mqtt_credentials_from_environment,
)
from receiver_protocol import (
    CLIP_RECEIVED_RESPONSE,
    CONNECTIVITY_REQUEST,
    CONNECTIVITY_RESPONSE,
    receive_clip,
    receive_exact,
)
from run_cry_detector import (
    DEFAULT_BINARY_TAIL,
    DEFAULT_SHARED_PREFIX,
    THRESHOLDS,
    CryDetector,
    SharedEfficientATEncoder,
)

CLASSIFIER_RUNTIME = (
    Path(__file__).resolve().parents[2]
    / "raspberry_classification_model"
    / "raspberry_pi"
)
if CLASSIFIER_RUNTIME.is_dir() and str(CLASSIFIER_RUNTIME) not in sys.path:
    sys.path.insert(0, str(CLASSIFIER_RUNTIME))

from run_cry_type_classifier import (  # noqa: E402
    DEFAULT_LABEL_MAP as DEFAULT_TYPE_LABEL_MAP,
)
from run_cry_type_classifier import (
    DEFAULT_TYPE_TAIL,
    CryTypeClassifier,
)


def pcm16_to_float32(payload: bytes) -> np.ndarray:
    return np.frombuffer(payload, dtype="<i2").astype(np.float32) / np.float32(32768.0)


def classify_clip(
    *,
    detector: CryDetector,
    type_classifier: CryTypeClassifier | None,
    client_address: tuple[str, int],
    esp32_metadata: dict[str, Any],
    payload: bytes,
    event_store: EventStore | None = None,
    shared_encoder: SharedEfficientATEncoder | None = None,
    received_at: datetime | None = None,
) -> dict[str, Any]:
    received_at = received_at or datetime.now(timezone.utc)
    waveform = pcm16_to_float32(payload)
    prepared = detector.prepare(waveform)
    encoded = shared_encoder.encode(prepared) if shared_encoder is not None else None
    result = (
        detector.score_encoded(encoded)
        if encoded is not None
        else detector.score_prepared(prepared)
    )
    type_result = None
    if not result["cry_detected"]:
        type_status = "skipped_binary_not_cry"
    elif type_classifier is None:
        type_status = "skipped_classifier_disabled"
    elif event_store is not None and not event_store.needs_initial_type_classification(
        received_at
    ):
        type_status = "skipped_active_episode"
    else:
        try:
            type_result = (
                type_classifier.classify_encoded(encoded)
                if encoded is not None
                else type_classifier.classify_prepared(prepared)
            )
            type_status = "classified_initial_episode_clip"
        except Exception:
            logging.exception("Cry-type classifier failed; preserving binary confirmation")
            type_status = "failed_classifier"
    record = {
        "received_at_utc": received_at.isoformat(),
        "client": {"host": client_address[0], "port": client_address[1]},
        "model_path": str(detector.model_path),
        "model_sha256": detector.model_sha256,
        "shared_prefix_path": (
            str(shared_encoder.model_path) if shared_encoder is not None else None
        ),
        "shared_prefix_sha256": (
            shared_encoder.model_sha256 if shared_encoder is not None else None
        ),
        "esp32": esp32_metadata,
        "raspberry_detector": result,
        "cry_type_classifier": type_result,
        "cry_type_status": type_status,
    }
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=3333)
    parser.add_argument("--shared-prefix", type=Path, default=DEFAULT_SHARED_PREFIX)
    parser.add_argument("--model", type=Path, default=DEFAULT_BINARY_TAIL)
    parser.add_argument("--type-model", type=Path, default=DEFAULT_TYPE_TAIL)
    parser.add_argument(
        "--type-label-map",
        type=Path,
        default=DEFAULT_TYPE_LABEL_MAP,
    )
    parser.add_argument(
        "--disable-type-classifier",
        action="store_true",
        help="Run only binary detection and skip informational cry-type inference.",
    )
    parser.add_argument(
        "--sensitivity",
        choices=sorted(THRESHOLDS),
        default="balanced",
        help="EfficientAT operating mode (default: balanced).",
    )
    parser.add_argument("--threshold", type=float)
    parser.add_argument(
        "--threads",
        type=int,
        default=max(1, min(4, os.cpu_count() or 1)),
    )
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--allow-unverified-model", action="store_true")
    parser.add_argument("--socket-timeout", type=float, default=15.0)
    parser.add_argument(
        "--disable-event-service",
        action="store_true",
        help="Disable episode persistence and MQTT publication for diagnostics.",
    )
    parser.add_argument(
        "--event-db",
        type=Path,
        default=Path("/var/lib/cry-monitor/events.sqlite3"),
    )
    parser.add_argument("--episode-gap-seconds", type=float, default=15.0)
    parser.add_argument("--mqtt-host", default="127.0.0.1")
    parser.add_argument("--mqtt-port", type=int, default=1883)
    parser.add_argument("--room-id", default="nursery")
    parser.add_argument("--sensor-node", default="nursery-esp32-01")
    parser.add_argument("--processing-node", default="raspberry-pi-01")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0 < args.socket_timeout <= 60:
        raise SystemExit("Socket timeout must be greater than zero and at most 60 seconds")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    threshold = (
        float(args.threshold)
        if args.threshold is not None
        else THRESHOLDS[args.sensitivity]
    )
    if not 0.0 <= threshold <= 1.0:
        raise SystemExit("Threshold must be between zero and one")

    shared_encoder = SharedEfficientATEncoder(
        args.shared_prefix.resolve(),
        threads=args.threads,
        verify_model=not args.allow_unverified_model,
    )
    detector = CryDetector(
        args.model.resolve(),
        threshold=threshold,
        threads=args.threads,
        verify_model=not args.allow_unverified_model,
    )
    type_classifier = None
    if not args.disable_type_classifier:
        type_classifier = CryTypeClassifier(
            args.type_model.resolve(),
            args.type_label_map.resolve(),
            threads=args.threads,
            verify_model=not args.allow_unverified_model,
        )
    print(
        f"EfficientAT shared prefix ready model={shared_encoder.model_path} "
        f"sha256={shared_encoder.model_sha256}",
        flush=True,
    )
    print(
        f"EfficientAT binary tail ready model={detector.model_path} "
        f"sha256={detector.model_sha256} "
        f"sensitivity={args.sensitivity} threshold={threshold:.9f}",
        flush=True,
    )
    if type_classifier is not None:
        print(
            f"Cry-type classifier ready model={type_classifier.model_path} "
            f"sha256={type_classifier.model_sha256} "
            f"abstention_threshold={type_classifier.abstention_threshold:.9f}",
            flush=True,
        )

    event_store = None
    mqtt_worker = None
    if not args.disable_event_service:
        if args.episode_gap_seconds <= 0:
            raise SystemExit("Episode gap must be greater than zero")
        mqtt_username, mqtt_password = mqtt_credentials_from_environment()
        event_store = EventStore(
            args.event_db.resolve(),
            episode_gap_seconds=args.episode_gap_seconds,
            room_id=args.room_id,
            sensor_node=args.sensor_node,
            processing_node=args.processing_node,
        )
        mqtt_worker = MqttOutboxWorker(
            event_store,
            host=args.mqtt_host,
            port=args.mqtt_port,
            username=mqtt_username,
            password=mqtt_password,
            processing_node=args.processing_node,
        )
        mqtt_worker.start()
        print(
            f"Cry-event service ready database={event_store.database_path} "
            f"episode_gap={args.episode_gap_seconds:.1f}s "
            f"mqtt={args.mqtt_host}:{args.mqtt_port}",
            flush=True,
        )

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((args.host, args.port))
            server.listen(4)
            print(
                f"Listening for ESP32 clips on {args.host}:{args.port}",
                flush=True,
            )

            while True:
                connection, client_address = server.accept()
                with connection:
                    connection.settimeout(args.socket_timeout)
                    payload = None
                    try:
                        deadline = time.monotonic() + args.socket_timeout
                        magic = receive_exact(connection, 4, deadline)
                        if magic == CONNECTIVITY_REQUEST:
                            connection.sendall(CONNECTIVITY_RESPONSE)
                            print(
                                "Connectivity check accepted "
                                f"client={client_address[0]}:{client_address[1]}",
                                flush=True,
                            )
                            continue

                        esp32_metadata, payload = receive_clip(connection, magic, deadline)
                        received_at = datetime.now(timezone.utc)
                        clip_id = "clip-" + hashlib.sha256(
                            args.sensor_node.encode()
                            + json.dumps(esp32_metadata, sort_keys=True).encode()
                            + payload
                        ).hexdigest()
                        if event_store is not None and event_store.has_clip(clip_id):
                            connection.sendall(CLIP_RECEIVED_RESPONSE)
                            if args.once:
                                break
                            continue
                        record = classify_clip(
                            detector=detector,
                            type_classifier=type_classifier,
                            shared_encoder=shared_encoder,
                            client_address=client_address,
                            esp32_metadata=esp32_metadata,
                            payload=payload,
                            event_store=event_store,
                            received_at=received_at,
                        )
                        record["clip_id"] = clip_id
                        transition = None
                        if event_store is not None:
                            transition = event_store.handle_inference(record)
                            if transition is not None:
                                print(
                                    "  event_service "
                                    f"event_id={transition['event_id']} "
                                    f"state={transition['state']} "
                                    f"revision={transition['revision']}",
                                    flush=True,
                                )
                        # Success means processing and the SQLite transaction finished.
                        # A lost ACK is safe: an exact retry is deduplicated above.
                        connection.sendall(CLIP_RECEIVED_RESPONSE)
                    except Exception as exc:
                        print(
                            f"Failed clip from {client_address[0]}:"
                            f"{client_address[1]}: {type(exc).__name__}: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                    finally:
                        # Release PCM on success, failure and duplicate retries.
                        payload = None
                if args.once:
                    break
    finally:
        if mqtt_worker is not None:
            mqtt_worker.stop()
        if event_store is not None:
            event_store.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
