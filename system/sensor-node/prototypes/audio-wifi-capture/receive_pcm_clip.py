#!/usr/bin/env python3
import argparse
import datetime as dt
import pathlib
import socket
import struct
import sys
import wave


HEADER_FORMAT = "<4sIHHI"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
HEADER_MAGIC = b"PCM1"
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
    header_data = recv_exact(conn, HEADER_SIZE)
    magic, sample_rate, channels, bits_per_sample, sample_count = struct.unpack(HEADER_FORMAT, header_data)

    if magic != HEADER_MAGIC:
        raise RuntimeError(f"Invalid header magic: {magic!r}")

    payload_size = sample_count * channels * (bits_per_sample // 8)
    payload = recv_exact(conn, payload_size)

    timestamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    output_path = output_dir / f"pcm-capture-{timestamp}.wav"
    save_wav(output_path, sample_rate, channels, bits_per_sample, payload)

    duration_seconds = sample_count / sample_rate if sample_rate else 0
    print(
        f"Saved {output_path} | sample_rate={sample_rate} channels={channels} "
        f"bits={bits_per_sample} samples={sample_count} duration={duration_seconds:.2f}s"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Receive a PCM clip over TCP and save it as WAV.")
    parser.add_argument("--host", default="0.0.0.0", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=3333, help="TCP port to listen on")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for saved WAV files",
    )
    args = parser.parse_args()

    output_dir = pathlib.Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.host, args.port))
        server.listen(1)

        print(f"Listening for PCM clips on {args.host}:{args.port}")
        print(f"Saving WAV files under {output_dir}")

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
