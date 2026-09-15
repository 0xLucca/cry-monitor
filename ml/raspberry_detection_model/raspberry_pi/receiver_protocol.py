"""Dependency-free parser for the ESP32 receiver wire protocol."""

from __future__ import annotations

import socket
import struct
from typing import Any

SOURCE_SAMPLE_RATE = 16_000
PCM1_HEADER_FORMAT = "<4sIHHI"
PCM1_HEADER_SIZE = struct.calcsize(PCM1_HEADER_FORMAT)
PCM2_HEADER_FORMAT = "<4sIHHIIffII"
PCM2_HEADER_SIZE = struct.calcsize(PCM2_HEADER_FORMAT)
MAX_CLIP_SECONDS = 30
CONNECTIVITY_REQUEST = b"CMP1"
CONNECTIVITY_RESPONSE = b"CMO1"
CLIP_RECEIVED_RESPONSE = b"CMO2"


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


def receive_clip(
    connection: socket.socket,
    magic: bytes | None = None,
) -> tuple[dict[str, Any], bytes]:
    if magic is None:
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
