#!/usr/bin/env python3
import argparse
import datetime as dt
import json
import pathlib
import socket
import struct
import sys
import wave


PCM1_HEADER_FORMAT = "<4sIHHI"
PCM1_HEADER_SIZE = struct.calcsize(PCM1_HEADER_FORMAT)
PCM2_HEADER_FORMAT = "<4sIHHIIffII"
PCM2_HEADER_SIZE = struct.calcsize(PCM2_HEADER_FORMAT)
DEFAULT_OUTPUT_DIR = pathlib.Path(__file__).resolve().parent / "captures"


def recv_exact(conn: socket.socket, length: int) -> bytes:
    data = bytearray()

    while len(data) < length:
        chunk = conn.recv(length - len(data))
        if not chunk:
            raise RuntimeError(f"Connection closed early: received {len(data)} of {length} bytes")
        data.extend(chunk)

    return bytes(data)


def save_wav(output_path: pathlib.Path, sample_rate: int, channels: int, bits_per_sample: int, payload: bytes) -> None:
    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(bits_per_sample // 8)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(payload)


def handle_connection(conn: socket.socket, output_dir: pathlib.Path) -> None:
    magic = recv_exact(conn, 4)

    if magic == b"PCM1":
        rest = recv_exact(conn, PCM1_HEADER_SIZE - 4)
        _, sample_rate, channels, bits_per_sample, sample_count = struct.unpack(
            PCM1_HEADER_FORMAT, magic + rest
        )
        metadata = {
            "format": "PCM1",
            "sample_rate": sample_rate,
            "channels": channels,
            "bits_per_sample": bits_per_sample,
            "sample_count": sample_count,
        }
    elif magic == b"PCM2":
        rest = recv_exact(conn, PCM2_HEADER_SIZE - 4)
        (
            _,
            sample_rate,
            channels,
            bits_per_sample,
            sample_count,
            pre_trigger_samples,
            trigger_score,
            trigger_threshold,
            inference_duration_us,
            sequence,
        ) = struct.unpack(PCM2_HEADER_FORMAT, magic + rest)
        metadata = {
            "format": "PCM2",
            "sample_rate": sample_rate,
            "channels": channels,
            "bits_per_sample": bits_per_sample,
            "sample_count": sample_count,
            "pre_trigger_samples": pre_trigger_samples,
            "trigger_score": trigger_score,
            "trigger_threshold": trigger_threshold,
            "inference_duration_us": inference_duration_us,
            "sequence": sequence,
        }
    else:
        raise RuntimeError(f"Invalid header magic: {magic!r}")

    payload_size = sample_count * channels * (bits_per_sample // 8)
    payload = recv_exact(conn, payload_size)

    timestamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    sequence_text = metadata.get("sequence", "legacy")
    output_stem = f"trigger-{sequence_text}-{timestamp}"
    output_path = output_dir / f"{output_stem}.wav"
    save_wav(output_path, sample_rate, channels, bits_per_sample, payload)

    metadata["wav_path"] = str(output_path)
    metadata["duration_seconds"] = sample_count / sample_rate if sample_rate else 0
    metadata_path = output_dir / f"{output_stem}.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved {output_path}")
    print(json.dumps(metadata, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Receive triggered PCM clips over TCP and save them as WAV plus JSON metadata."
    )
    parser.add_argument("--host", default="0.0.0.0", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=3333, help="TCP port to listen on")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for saved WAV files and metadata",
    )
    args = parser.parse_args()

    output_dir = pathlib.Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.host, args.port))
        server.listen(1)

        print(f"Listening for triggered PCM clips on {args.host}:{args.port}")
        print(f"Saving captures under {output_dir}")

        while True:
            conn, addr = server.accept()
            print(f"Accepted connection from {addr[0]}:{addr[1]}")

            with conn:
                try:
                    handle_connection(conn, output_dir)
                except Exception as exc:
                    print(f"Failed to receive clip: {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
