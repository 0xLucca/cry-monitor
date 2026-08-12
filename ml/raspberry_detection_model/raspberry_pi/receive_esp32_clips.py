#!/usr/bin/env python3
"""Receive ESP32 trigger clips and classify them with the EfficientAT detector."""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import struct
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from run_cry_detector import (
    DEFAULT_MODEL,
    SOURCE_SAMPLE_RATE,
    THRESHOLDS,
    CryDetector,
)
from cry_event_service import (
    EventStore,
    MqttOutboxWorker,
    mqtt_credentials_from_environment,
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
    DEFAULT_MODEL as DEFAULT_TYPE_MODEL,
    CryTypeClassifier,
)

PCM1_HEADER_FORMAT = "<4sIHHI"
PCM1_HEADER_SIZE = struct.calcsize(PCM1_HEADER_FORMAT)
PCM2_HEADER_FORMAT = "<4sIHHIIffII"
PCM2_HEADER_SIZE = struct.calcsize(PCM2_HEADER_FORMAT)
MAX_CLIP_SECONDS = 30


def receive_exact(connection: socket.socket, length: int) -> bytes:
    payload = bytearray()
    while len(payload) < length:
        chunk = connection.recv(length - len(payload))
        if not chunk:
            raise RuntimeError(
                f"Connection closed after {len(payload)} of {length} bytes"
            )
        payload.extend(chunk)
    return bytes(payload)


def receive_clip(connection: socket.socket) -> tuple[dict[str, Any], bytes]:
    magic = receive_exact(connection, 4)
    if magic == b"PCM1":
        header = magic + receive_exact(connection, PCM1_HEADER_SIZE - 4)
        (
            _,
            sample_rate,
            channels,
            bits_per_sample,
            sample_count,
        ) = struct.unpack(PCM1_HEADER_FORMAT, header)
        metadata: dict[str, Any] = {
            "protocol": "PCM1",
            "sample_rate_hz": sample_rate,
            "channels": channels,
            "bits_per_sample": bits_per_sample,
            "sample_count": sample_count,
        }
    elif magic == b"PCM2":
        header = magic + receive_exact(connection, PCM2_HEADER_SIZE - 4)
        (
            _,
            sample_rate,
            channels,
            bits_per_sample,
            sample_count,
            pre_trigger_samples,
            esp32_trigger_score,
            esp32_trigger_threshold,
            esp32_inference_duration_us,
            sequence,
        ) = struct.unpack(PCM2_HEADER_FORMAT, header)
        metadata = {
            "protocol": "PCM2",
            "sample_rate_hz": sample_rate,
            "channels": channels,
            "bits_per_sample": bits_per_sample,
            "sample_count": sample_count,
            "pre_trigger_samples": pre_trigger_samples,
            "esp32_trigger_score": esp32_trigger_score,
            "esp32_trigger_threshold": esp32_trigger_threshold,
            "esp32_inference_duration_us": esp32_inference_duration_us,
            "sequence": sequence,
        }
    else:
        raise RuntimeError(f"Unsupported clip header {magic!r}")

    if sample_rate != SOURCE_SAMPLE_RATE:
        raise RuntimeError(
            f"Expected {SOURCE_SAMPLE_RATE} Hz audio, received {sample_rate} Hz"
        )
    if channels != 1:
        raise RuntimeError(f"Expected mono audio, received {channels} channels")
    if bits_per_sample != 16:
        raise RuntimeError(f"Expected PCM16 audio, received {bits_per_sample} bits")
    if sample_count <= 0 or sample_count > sample_rate * MAX_CLIP_SECONDS:
        raise RuntimeError(f"Invalid sample count: {sample_count}")

    payload_size = sample_count * channels * (bits_per_sample // 8)
    payload = receive_exact(connection, payload_size)
    metadata["duration_seconds"] = sample_count / sample_rate
    return metadata, payload


def pcm16_to_float32(payload: bytes) -> np.ndarray:
    return np.frombuffer(payload, dtype="<i2").astype(np.float32) / np.float32(
        32768.0
    )


def save_wav(path: Path, metadata: dict[str, Any], payload: bytes) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(int(metadata["channels"]))
        wav_file.setsampwidth(int(metadata["bits_per_sample"]) // 8)
        wav_file.setframerate(int(metadata["sample_rate_hz"]))
        wav_file.writeframes(payload)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()


def output_stem(metadata: dict[str, Any], received_at: datetime) -> str:
    timestamp = received_at.strftime("%Y%m%d-%H%M%S-%f")
    sequence = metadata.get("sequence", "legacy")
    return f"esp32-trigger-{sequence}-{timestamp}"


def classify_clip(
    *,
    detector: CryDetector,
    type_classifier: CryTypeClassifier | None,
    client_address: tuple[str, int],
    esp32_metadata: dict[str, Any],
    payload: bytes,
    output_dir: Path,
    event_log_path: Path,
    save_audio: bool,
) -> dict[str, Any]:
    received_at = datetime.now(timezone.utc)
    stem = output_stem(esp32_metadata, received_at)
    wav_path = output_dir / f"{stem}.wav"
    metadata_path = output_dir / f"{stem}.json"

    if save_audio:
        save_wav(wav_path, esp32_metadata, payload)

    waveform = pcm16_to_float32(payload)
    result = detector.score(waveform)
    type_result = (
        type_classifier.classify(waveform)
        if result["cry_detected"] and type_classifier is not None
        else None
    )
    record = {
        "received_at_utc": received_at.isoformat(),
        "client": {"host": client_address[0], "port": client_address[1]},
        "wav_path": str(wav_path) if save_audio else None,
        "model_path": str(detector.model_path),
        "model_sha256": detector.model_sha256,
        "esp32": esp32_metadata,
        "raspberry_detector": result,
        "cry_type_classifier": type_result,
    }
    metadata_path.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    append_jsonl(event_log_path, record)
    return record


def display_event(record: dict[str, Any]) -> None:
    esp32 = record["esp32"]
    result = record["raspberry_detector"]
    decision = "CRY" if result["cry_detected"] else "NON_CRY"
    sequence = esp32.get("sequence", "legacy")
    esp32_score = esp32.get("esp32_trigger_score")
    esp32_score_text = (
        f"{esp32_score:.6f}" if isinstance(esp32_score, float) else "n/a"
    )
    print(
        f"[{record['received_at_utc']}] "
        f"decision={decision} "
        f"pi_score={result['score']:.6f} "
        f"threshold={result['threshold']:.6f} "
        f"esp32_score={esp32_score_text} "
        f"sequence={sequence} "
        f"duration={esp32['duration_seconds']:.3f}s "
        f"latency={result['total_ms']:.1f}ms "
        f"client={record['client']['host']} "
        f"wav={record['wav_path']}",
        flush=True,
    )
    scores = " ".join(
        f"{item['start_s']:.1f}-{item['end_s']:.1f}s:{item['score']:.4f}"
        for item in result["instance_scores"]
    )
    print(f"  instances {scores}", flush=True)
    type_result = record["cry_type_classifier"]
    if type_result is not None:
        print(
            f"  cry_type label={type_result['label']} "
            f"candidate={type_result['candidate_label']} "
            f"confidence={type_result['confidence']:.4f} "
            f"accepted={type_result['accepted']} "
            f"latency={type_result['total_ms']:.1f}ms",
            flush=True,
        )
        probabilities = " ".join(
            f"{label}={probability:.3f}"
            for label, probability in type_result["probabilities"].items()
        )
        print(f"  type_probabilities {probabilities}", flush=True)
    else:
        print("  cry_type skipped (binary detector did not confirm cry)", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=3333)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--type-model", type=Path, default=DEFAULT_TYPE_MODEL)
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "esp32_captures",
    )
    parser.add_argument(
        "--event-log",
        type=Path,
        help="JSONL event log (default: OUTPUT_DIR/events.jsonl).",
    )
    parser.add_argument("--no-save-audio", action="store_true")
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

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    event_log_path = (
        args.event_log.resolve()
        if args.event_log is not None
        else output_dir / "events.jsonl"
    )
    event_log_path.parent.mkdir(parents=True, exist_ok=True)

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
        f"EfficientAT ready model={detector.model_path} "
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
                f"Listening for ESP32 clips on {args.host}:{args.port}; "
                f"captures={output_dir}; events={event_log_path}",
                flush=True,
            )

            while True:
                connection, client_address = server.accept()
                started = time.perf_counter()
                with connection:
                    connection.settimeout(args.socket_timeout)
                    try:
                        esp32_metadata, payload = receive_clip(connection)
                        record = classify_clip(
                            detector=detector,
                            type_classifier=type_classifier,
                            client_address=client_address,
                            esp32_metadata=esp32_metadata,
                            payload=payload,
                            output_dir=output_dir,
                            event_log_path=event_log_path,
                            save_audio=not args.no_save_audio,
                        )
                        display_event(record)
                        if event_store is not None:
                            transition = event_store.handle_inference(record)
                            if transition is None:
                                print("  event_service rejected_candidate", flush=True)
                            else:
                                print(
                                    "  event_service "
                                    f"event_id={transition['event_id']} "
                                    f"state={transition['state']} "
                                    f"revision={transition['revision']}",
                                    flush=True,
                                )
                        print(
                            "  receive_to_log="
                            f"{(time.perf_counter() - started) * 1000.0:.1f}ms",
                            flush=True,
                        )
                    except Exception as exc:
                        print(
                            f"Failed clip from {client_address[0]}:"
                            f"{client_address[1]}: {type(exc).__name__}: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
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
