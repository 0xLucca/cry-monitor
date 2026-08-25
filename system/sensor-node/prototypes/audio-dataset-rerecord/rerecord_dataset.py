#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shlex
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import serial
import soundfile as sf


REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SOURCE_ROOT = REPO_ROOT / "ml" / "datasets" / "esp32_trigger_dataset_normalized"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "ml" / "datasets" / "esp32_trigger_dataset_rerecorded_mic"
DEFAULT_SERIAL_LOG_PATH = Path(__file__).resolve().parent / "serial_session.log"
HEADER_FORMAT = "<4sIHHI"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
HEADER_MAGIC = b"PCM1"
EXPECTED_SAMPLE_RATE = 16000
EXPECTED_CHANNELS = 1
EXPECTED_BITS_PER_SAMPLE = 16
READY_TIMEOUT_SECONDS = 20.0
COMMAND_TIMEOUT_SECONDS = 45.0
RECEIVE_TIMEOUT_SECONDS = 90.0


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_kv_line(line: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for token in line.strip().split()[1:]:
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        values[key] = value
    return values


def sanitize_sample_id(index: int, label: str, wav_path: Path) -> str:
    safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in wav_path.stem).strip("_")
    if not safe_stem:
        safe_stem = "sample"
    prefix = f"{index:05d}_{label}_"
    budget = 63 - len(prefix)
    return prefix + safe_stem[:budget]


def detect_local_ipv4() -> str:
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("8.8.8.8", 80))
        return str(probe.getsockname()[0])
    finally:
        probe.close()


def inspect_source_wav(path: Path) -> dict[str, Any]:
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        compression = wav_file.getcomptype()

    if channels < 1:
        raise ValueError(f"{path} must contain at least one PCM16 channel, got channels={channels}")
    if sample_width != EXPECTED_BITS_PER_SAMPLE // 8:
        raise ValueError(f"{path} must be 16-bit PCM, got sample_width={sample_width}")
    if compression != "NONE":
        raise ValueError(f"{path} must be uncompressed PCM WAV, got compression={compression}")

    return {
        "source_channels": channels,
        "source_sample_rate": sample_rate,
        "sample_count": frame_count,
        "duration_seconds": frame_count / float(sample_rate),
    }


def collect_wav_paths(source_root: Path, label: str) -> list[tuple[str, Path, Path]]:
    collected: list[tuple[str, Path, Path]] = []

    if label == "all":
        for wav_path in sorted(source_root.rglob("*.wav")):
            relative_path = wav_path.resolve().relative_to(source_root)
            label_name = relative_path.parts[0] if len(relative_path.parts) > 1 else "root"
            collected.append((label_name, wav_path.resolve(), relative_path))
        return collected

    label_dir = source_root / label
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Missing source label directory: {label_dir}")

    for wav_path in sorted(label_dir.rglob("*.wav")):
        relative_path = wav_path.resolve().relative_to(source_root)
        collected.append((label, wav_path.resolve(), relative_path))

    return collected


def build_output_path(output_root: Path, relative_source_path: Path) -> Path:
    return output_root / relative_source_path.parent / f"{relative_source_path.stem}_rerecorded{relative_source_path.suffix}"


def prepare_playback_wav(source_path: Path, temp_dir: Path) -> tuple[Path, int]:
    audio, _ = librosa.load(str(source_path), sr=EXPECTED_SAMPLE_RATE, mono=True)
    clipped = np.clip(audio, -1.0, 0.9999695)
    pcm16 = np.round(clipped * 32768.0).astype(np.int16)
    playback_path = temp_dir / f"{source_path.stem}_playback_16k.wav"
    sf.write(str(playback_path), pcm16, EXPECTED_SAMPLE_RATE, subtype="PCM_16")
    return playback_path, int(pcm16.shape[0])


def append_csv_row(path: Path, fieldnames: list[str], row: dict[str, Any]) -> None:
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def append_jsonl_row(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_progress_state(path: Path, state: dict[str, Any]) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(state, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    temp_path.replace(path)


def read_progress_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def play_wav(path: Path, player_cmd: str) -> None:
    command = shlex.split(player_cmd) + [str(path)]
    subprocess.run(command, check=True)


def recv_exact(conn: socket.socket, length: int) -> bytes:
    data = bytearray()
    while len(data) < length:
        chunk = conn.recv(length - len(data))
        if not chunk:
            raise RuntimeError(f"Connection closed early: received {len(data)} of {length} bytes")
        data.extend(chunk)
    return bytes(data)


@dataclass
class ReceiveResult:
    output_path: Path
    sample_rate: int
    channels: int
    bits_per_sample: int
    sample_count: int
    payload_bytes: int


class CaptureReceiver(threading.Thread):
    def __init__(
        self,
        listener: socket.socket,
        output_path: Path,
        expected_sample_count: int,
        timeout_seconds: float,
    ) -> None:
        super().__init__(daemon=True)
        self.listener = listener
        self.output_path = output_path
        self.expected_sample_count = expected_sample_count
        self.timeout_seconds = timeout_seconds
        self.result: ReceiveResult | None = None
        self.error: Exception | None = None

    def run(self) -> None:
        part_path = self.output_path.with_suffix(self.output_path.suffix + ".part")
        conn: socket.socket | None = None

        try:
            self.listener.settimeout(self.timeout_seconds)
            conn, _addr = self.listener.accept()
            conn.settimeout(self.timeout_seconds)

            header_data = recv_exact(conn, HEADER_SIZE)
            magic, sample_rate, channels, bits_per_sample, sample_count = struct.unpack(HEADER_FORMAT, header_data)

            if magic != HEADER_MAGIC:
                raise RuntimeError(f"Unexpected payload magic: {magic!r}")
            if sample_rate != EXPECTED_SAMPLE_RATE:
                raise RuntimeError(f"Unexpected sample rate: {sample_rate}")
            if channels != EXPECTED_CHANNELS:
                raise RuntimeError(f"Unexpected channel count: {channels}")
            if bits_per_sample != EXPECTED_BITS_PER_SAMPLE:
                raise RuntimeError(f"Unexpected bits_per_sample: {bits_per_sample}")
            if sample_count != self.expected_sample_count:
                raise RuntimeError(
                    f"Unexpected sample count: expected {self.expected_sample_count}, got {sample_count}"
                )

            payload_bytes = sample_count * channels * (bits_per_sample // 8)
            remaining = payload_bytes
            self.output_path.parent.mkdir(parents=True, exist_ok=True)

            with wave.open(str(part_path), "wb") as wav_file:
                wav_file.setnchannels(channels)
                wav_file.setsampwidth(bits_per_sample // 8)
                wav_file.setframerate(sample_rate)

                while remaining > 0:
                    chunk = conn.recv(min(remaining, 4096))
                    if not chunk:
                        raise RuntimeError(
                            f"Connection closed early while receiving payload: missing {remaining} bytes"
                        )
                    wav_file.writeframes(chunk)
                    remaining -= len(chunk)

            part_path.replace(self.output_path)
            self.result = ReceiveResult(
                output_path=self.output_path,
                sample_rate=sample_rate,
                channels=channels,
                bits_per_sample=bits_per_sample,
                sample_count=sample_count,
                payload_bytes=payload_bytes,
            )
        except Exception as exc:  # noqa: BLE001
            self.error = exc
            if part_path.exists():
                part_path.unlink()
        finally:
            if conn is not None:
                conn.close()


class SerialRerecordClient:
    def __init__(self, port: str, baud: int, timeout_seconds: float, raw_log_path: Path) -> None:
        self.port = port
        self.timeout_seconds = timeout_seconds
        self.raw_log_path = raw_log_path
        self.serial = serial.Serial(baudrate=baud, timeout=0.2, write_timeout=5)
        self.serial.dtr = False
        self.serial.rts = False
        self.serial.port = port
        self.serial.open()
        self._reset_target()

    def close(self) -> None:
        self.serial.close()

    def _reset_target(self) -> None:
        self.serial.setDTR(False)
        self.serial.setRTS(False)
        time.sleep(0.2)
        self.serial.reset_input_buffer()
        self.serial.setDTR(True)
        self.serial.setRTS(True)

    def _log_line(self, line: str) -> None:
        with self.raw_log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def _readline(self) -> str | None:
        raw = self.serial.readline()
        if not raw:
            return None
        line = raw.decode("utf-8", errors="replace").strip()
        if line:
            self._log_line(line)
        return line or None

    def wait_for_ready(self) -> dict[str, str]:
        deadline = time.time() + READY_TIMEOUT_SECONDS
        while time.time() < deadline:
            line = self._readline()
            if line is None:
                continue
            if line.startswith("REC_READY "):
                return parse_kv_line(line)
        raise TimeoutError(f"Timed out waiting for REC_READY on {self.port}")

    def send_line(self, line: str) -> None:
        self.serial.write((line + "\n").encode("utf-8"))
        self.serial.flush()

    def _wait_for_event(
        self,
        sample_id: str,
        ok_prefixes: tuple[str, ...],
        timeout_seconds: float,
        ignored_prefixes: tuple[str, ...] = (),
    ) -> tuple[str, dict[str, str]]:
        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            line = self._readline()
            if line is None:
                continue

            if any(line.startswith(prefix) for prefix in ignored_prefixes):
                continue

            if line.startswith("REC_ERROR "):
                values = parse_kv_line(line)
                error_sample_id = values.get("sample_id", "unknown")
                if error_sample_id in {sample_id, "unknown"}:
                    raise RuntimeError(f"Device error for {sample_id}: {values.get('reason', 'unknown')}")
                continue

            if line.startswith("REC_ABORTED "):
                values = parse_kv_line(line)
                aborted_sample_id = values.get("sample_id", "unknown")
                if aborted_sample_id == sample_id:
                    raise RuntimeError(f"Capture aborted for {sample_id}: {values.get('reason', 'unknown')}")
                continue

            for prefix in ok_prefixes:
                if line.startswith(prefix):
                    values = parse_kv_line(line)
                    if values.get("sample_id") == sample_id:
                        return line, values

        raise TimeoutError(f"Timed out waiting for {ok_prefixes} for {sample_id}")

    def arm(self, sample_id: str, sample_count: int, server_host: str, server_port: int) -> None:
        self.send_line(
            f"ARM sample_id={sample_id} sample_count={sample_count} server_host={server_host} server_port={server_port}"
        )
        self._wait_for_event(sample_id, ("REC_ARMED ",), COMMAND_TIMEOUT_SECONDS)

    def start(self, sample_id: str, delay_ms: int) -> None:
        self.send_line(f"START sample_id={sample_id} delay_ms={delay_ms}")
        self._wait_for_event(sample_id, ("REC_WAITING ",), COMMAND_TIMEOUT_SECONDS)

    def stop(self, sample_id: str) -> None:
        self.send_line(f"STOP sample_id={sample_id}")

    def wait_for_upload_done(self, sample_id: str) -> dict[str, str]:
        _line, values = self._wait_for_event(
            sample_id,
            ("REC_UPLOAD_DONE ",),
            RECEIVE_TIMEOUT_SECONDS,
            ignored_prefixes=("REC_CAPTURE_DONE ",),
        )
        return values


def drain_pending_connections(listener: socket.socket) -> None:
    listener.setblocking(False)
    try:
        while True:
            conn, _addr = listener.accept()
            conn.close()
    except BlockingIOError:
        return
    finally:
        listener.setblocking(True)


def build_row(
    sample_id: str,
    label: str,
    source_path: Path,
    output_path: Path,
    source_sample_count: int,
    received_sample_count: int | None,
    status: str,
    error: str,
    started_at: str,
    finished_at: str,
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "label": label,
        "source_path": str(source_path),
        "output_path": str(output_path),
        "source_sample_count": source_sample_count,
        "received_sample_count": "" if received_sample_count is None else received_sample_count,
        "status": status,
        "error": error,
        "started_at": started_at,
        "finished_at": finished_at,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rerecord a source WAV dataset through the ESP32 microphone path."
    )
    parser.add_argument("--serial-port", required=True, help="Serial port, for example /dev/cu.usbmodemXXXX")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
    parser.add_argument("--source-root", default=str(DEFAULT_SOURCE_ROOT), help="Source dataset root")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Output dataset root")
    parser.add_argument("--server-host", default="", help="IPv4 address the ESP32 should connect back to")
    parser.add_argument("--bind-host", default="0.0.0.0", help="Host interface to bind the TCP receiver")
    parser.add_argument("--server-port", type=int, default=3333, help="TCP port for incoming PCM1 clips")
    parser.add_argument(
        "--label",
        default="all",
        help="Subset directory under source-root to rerecord, or 'all' for the full tree",
    )
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of clips to process")
    parser.add_argument(
        "--random",
        action="store_true",
        help="Shuffle the collected clip list before applying --limit.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="Optional seed used when --random is enabled.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace output WAVs that already exist")
    parser.add_argument("--fail-fast", action="store_true", help="Stop on the first failure")
    parser.add_argument(
        "--post-ready-delay-ms",
        type=int,
        default=0,
        help="Optional delay after REC_READY before the first ARM command.",
    )
    parser.add_argument(
        "--start-delay-ms",
        type=int,
        default=250,
        help="Delay between START acknowledgement and actual ESP32 capture start",
    )
    parser.add_argument("--player-cmd", default="/usr/bin/afplay", help="Playback command used for the source WAV")
    args = parser.parse_args()

    source_root = Path(args.source_root).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    csv_path = output_root / "run_summary.csv"
    jsonl_path = output_root / "run_summary.jsonl"
    progress_path = output_root / "progress_state.json"
    serial_log_path = DEFAULT_SERIAL_LOG_PATH
    serial_log_path.parent.mkdir(parents=True, exist_ok=True)
    serial_log_path.write_text("", encoding="utf-8")

    advertised_host = args.server_host or detect_local_ipv4()
    items = collect_wav_paths(source_root, args.label)
    temp_playback_root = Path(tempfile.mkdtemp(prefix="audio-dataset-rerecord-"))
    if args.random:
        randomizer = random.Random(args.random_seed)
        randomizer.shuffle(items)
    if args.limit > 0:
        items = items[: args.limit]

    fieldnames = [
        "sample_id",
        "label",
        "source_path",
        "output_path",
        "source_sample_count",
        "received_sample_count",
        "status",
        "error",
        "started_at",
        "finished_at",
    ]

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((args.bind_host, args.server_port))
    listener.listen(1)

    client = SerialRerecordClient(args.serial_port, args.baud, RECEIVE_TIMEOUT_SECONDS, serial_log_path)

    success_count = 0
    skipped_count = 0
    failed_count = 0
    run_started_at = utc_now_iso()

    try:
        ready = client.wait_for_ready()
        print(f"Device ready: {ready}")
        print(f"TCP receiver listening on {args.bind_host}:{args.server_port}; advertising {advertised_host}")
        if args.post_ready_delay_ms > 0:
            delay_seconds = args.post_ready_delay_ms / 1000.0
            print(f"Waiting {delay_seconds:.3f}s after REC_READY before first ARM")
            time.sleep(delay_seconds)

        write_progress_state(
            progress_path,
            {
                "status": "running",
                "started_at": run_started_at,
                "updated_at": run_started_at,
                "source_root": str(source_root),
                "output_root": str(output_root),
                "label_filter": args.label,
                "limit": args.limit,
                "random_order": args.random,
                "random_seed": args.random_seed,
                "overwrite": args.overwrite,
                "post_ready_delay_ms": args.post_ready_delay_ms,
                "start_delay_ms": args.start_delay_ms,
                "player_cmd": args.player_cmd,
                "serial_port": args.serial_port,
                "server_host": advertised_host,
                "server_port": args.server_port,
                "total_items": len(items),
                "success_count": success_count,
                "skipped_count": skipped_count,
                "failed_count": failed_count,
                "last_item": None,
                "last_successful_item": None,
            },
        )

        for index, (label, source_path, relative_source_path) in enumerate(items):
            sample_id = sanitize_sample_id(index, label, source_path)
            output_path = build_output_path(output_root, relative_source_path)
            started_at = utc_now_iso()
            source_sample_count = 0
            received_sample_count: int | None = None
            error_text = ""
            status = "failed"

            if output_path.exists() and not args.overwrite:
                status = "skipped_existing"
                skipped_count += 1
                row = build_row(
                    sample_id,
                    label,
                    source_path,
                    output_path,
                    source_sample_count,
                    received_sample_count,
                    status,
                    error_text,
                    started_at,
                    utc_now_iso(),
                )
                append_csv_row(csv_path, fieldnames, row)
                append_jsonl_row(jsonl_path, row)
                existing = read_progress_state(progress_path)
                write_progress_state(
                    progress_path,
                    {
                        "status": "running",
                        "started_at": run_started_at,
                        "updated_at": utc_now_iso(),
                        "source_root": str(source_root),
                        "output_root": str(output_root),
                        "label_filter": args.label,
                        "limit": args.limit,
                        "random_order": args.random,
                        "random_seed": args.random_seed,
                        "overwrite": args.overwrite,
                        "post_ready_delay_ms": args.post_ready_delay_ms,
                        "start_delay_ms": args.start_delay_ms,
                        "player_cmd": args.player_cmd,
                        "serial_port": args.serial_port,
                        "server_host": advertised_host,
                        "server_port": args.server_port,
                        "total_items": len(items),
                        "success_count": success_count,
                        "skipped_count": skipped_count,
                        "failed_count": failed_count,
                        "last_item": row,
                        "last_successful_item": existing.get("last_successful_item"),
                    },
                )
                print(f"[skip] {source_path.name} -> {output_path}")
                continue

            receiver: CaptureReceiver | None = None

            try:
                validation = inspect_source_wav(source_path)
                playback_path, source_sample_count = prepare_playback_wav(source_path, temp_playback_root)
                drain_pending_connections(listener)

                if args.overwrite and output_path.exists():
                    output_path.unlink()

                client.arm(sample_id, source_sample_count, advertised_host, args.server_port)
                receiver = CaptureReceiver(listener, output_path, source_sample_count, RECEIVE_TIMEOUT_SECONDS)
                receiver.start()

                client.start(sample_id, args.start_delay_ms)
                print(
                    f"[play] {label} {source_path.name} duration={validation['duration_seconds']:.3f}s "
                    f"source_channels={validation['source_channels']} "
                    f"source_rate={validation['source_sample_rate']} playback_rate={EXPECTED_SAMPLE_RATE} "
                    f"samples={source_sample_count} start_delay_ms={args.start_delay_ms}"
                )
                play_wav(playback_path, args.player_cmd)

                receiver.join(RECEIVE_TIMEOUT_SECONDS)
                if receiver.is_alive():
                    raise TimeoutError(f"Timed out receiving WAV for {sample_id}")
                if receiver.error is not None:
                    raise receiver.error
                if receiver.result is None:
                    raise RuntimeError(f"Missing receive result for {sample_id}")

                received_sample_count = receiver.result.sample_count
                upload_result = client.wait_for_upload_done(sample_id)
                if received_sample_count != source_sample_count:
                    raise RuntimeError(
                        f"Sample count mismatch for {sample_id}: source={source_sample_count}, "
                        f"received={received_sample_count}"
                    )

                status = "success"
                success_count += 1
                print(
                    f"[ok] {source_path.name} -> {output_path} "
                    f"bytes_sent={upload_result.get('bytes_sent', 'unknown')}"
                )
            except Exception as exc:  # noqa: BLE001
                failed_count += 1
                error_text = str(exc)
                status = "failed"
                if output_path.exists():
                    output_path.unlink()
                print(f"[fail] {source_path.name}: {error_text}", file=sys.stderr)
                if args.fail_fast:
                    row = build_row(
                        sample_id,
                        label,
                        source_path,
                        output_path,
                        source_sample_count,
                        received_sample_count,
                        status,
                        error_text,
                        started_at,
                        utc_now_iso(),
                    )
                    append_csv_row(csv_path, fieldnames, row)
                    append_jsonl_row(jsonl_path, row)
                    existing = read_progress_state(progress_path)
                    write_progress_state(
                        progress_path,
                        {
                            "status": "stopped_on_failure",
                            "started_at": run_started_at,
                            "updated_at": utc_now_iso(),
                            "source_root": str(source_root),
                            "output_root": str(output_root),
                            "label_filter": args.label,
                            "limit": args.limit,
                            "random_order": args.random,
                            "random_seed": args.random_seed,
                            "overwrite": args.overwrite,
                            "post_ready_delay_ms": args.post_ready_delay_ms,
                            "start_delay_ms": args.start_delay_ms,
                            "player_cmd": args.player_cmd,
                            "serial_port": args.serial_port,
                            "server_host": advertised_host,
                            "server_port": args.server_port,
                            "total_items": len(items),
                            "success_count": success_count,
                            "skipped_count": skipped_count,
                            "failed_count": failed_count,
                            "last_item": row,
                            "last_successful_item": existing.get("last_successful_item"),
                        },
                    )
                    raise
            finally:
                if receiver is not None and receiver.is_alive():
                    receiver.join(timeout=1.0)

            row = build_row(
                sample_id,
                label,
                source_path,
                output_path,
                source_sample_count,
                received_sample_count,
                status,
                error_text,
                started_at,
                utc_now_iso(),
            )
            append_csv_row(csv_path, fieldnames, row)
            append_jsonl_row(jsonl_path, row)
            existing = read_progress_state(progress_path)
            progress_state: dict[str, Any] = {
                "status": "running",
                "started_at": run_started_at,
                "updated_at": utc_now_iso(),
                "source_root": str(source_root),
                "output_root": str(output_root),
                "label_filter": args.label,
                "limit": args.limit,
                "random_order": args.random,
                "random_seed": args.random_seed,
                "overwrite": args.overwrite,
                "post_ready_delay_ms": args.post_ready_delay_ms,
                "start_delay_ms": args.start_delay_ms,
                "player_cmd": args.player_cmd,
                "serial_port": args.serial_port,
                "server_host": advertised_host,
                "server_port": args.server_port,
                "total_items": len(items),
                "success_count": success_count,
                "skipped_count": skipped_count,
                "failed_count": failed_count,
                "last_item": row,
                "last_successful_item": row if status == "success" else None,
            }
            if status != "success":
                progress_state["last_successful_item"] = existing.get("last_successful_item")
            write_progress_state(progress_path, progress_state)

    finally:
        client.close()
        listener.close()
        for temp_wav in temp_playback_root.glob("*.wav"):
            temp_wav.unlink()
        temp_playback_root.rmdir()

    final_status = "completed" if failed_count == 0 else "completed_with_failures"
    final_progress = read_progress_state(progress_path)
    final_progress.update(
        {
            "status": final_status,
            "updated_at": utc_now_iso(),
            "success_count": success_count,
            "skipped_count": skipped_count,
            "failed_count": failed_count,
        }
    )
    write_progress_state(progress_path, final_progress)

    print(
        f"Finished rerecording run: success={success_count} skipped={skipped_count} failed={failed_count} "
        f"csv={csv_path} jsonl={jsonl_path} progress={progress_path}"
    )
    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
