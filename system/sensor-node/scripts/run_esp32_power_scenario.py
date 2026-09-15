#!/usr/bin/env python3
"""Run locked acoustic scenarios for ESP32 power comparisons."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
SCENARIO_ID = "esp32-power-comparison-10min-v2"
SCENARIO_DURATION_SECONDS = 600.0
INITIAL_SILENCE_SECONDS = 60.0
FINAL_SILENCE_START_SECONDS = 540.0
DEFAULT_SEED = 20260903
DEFAULT_VOLUME = 3.0
EXPECTED_SAMPLE_RATE = 16_000
EXPECTED_CHANNELS = 1
EXPECTED_SAMPLE_WIDTH = 2
MAX_START_DRIFT_SECONDS = 0.250

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_ROOT = (
    REPOSITORY_ROOT / "ml" / "datasets" / "esp32_trigger_dataset_normalized"
)
MANIFEST_NAME = "scenario.json"

# These six original Donate-a-Cry recordings contain infant crying rather than
# the synthetic ICSD mixtures used by v1, which could include adult speech.
# They come from distinct recording families and are among the highest-scoring
# held-out Donate-a-Cry examples for the deployed v3 trigger model.
PREFERRED_SOURCE_NAMES = {
    "cry": (
        "donateacry_donateacry_corpus_cleaned_and_updated_data_discomfort_"
        "10a40438_09aa_4a21_83b4_8119f03f7a11_1430925142_1_0_f_26_dc_"
        "585aea2fe1.wav",
        "donateacry_donateacry_corpus_cleaned_and_updated_data_hungry_"
        "f4a0c710_ac2d_42e0_8ea9_3e4cac31ee20_1430318400_1_0_m_04_hu_"
        "8e4cdf7225.wav",
        "donateacry_donateacry_corpus_cleaned_and_updated_data_tired_"
        "06c4cfa2_7fa6_4fda_91a1_ea186a4acc64_1430029237378_1_7_f_26_ti_"
        "a16157c8a9.wav",
        "donateacry_donateacry_corpus_cleaned_and_updated_data_hungry_"
        "cde108d0_62c3_47f8_82c4_233c9fba5cdd_1436884444242_1_7_m_48_hu_"
        "3ac34f8303.wav",
        "donateacry_donateacry_corpus_cleaned_and_updated_data_hungry_"
        "5728ddd6_149b_412f_a14b_c29b9b5e415f_1432635047_1_0_m_26_hu_"
        "addc1995dc.wav",
        "donateacry_donateacry_corpus_cleaned_and_updated_data_discomfort_"
        "d1cb71f9_ef76_49b3_a703_41d557444d21_1436863419_1_1_f_26_dc_"
        "7d95816de1.wav",
    ),
    "non_cry": (
        "urbansound8k_audio_fold10_197554_2_0_23_96ccb8c280.wav",
    ),
}

# Absolute offsets keep both firmware runs on the same acoustic timeline. The
# 60-second quiet phases allow the low-power firmware to pass its ten-second
# inactivity timeout and remain in deep sleep long enough to measure it.
PHASES = (
    {"name": "initial_silence", "start_seconds": 0.0, "end_seconds": 60.0},
    {"name": "isolated_activity", "start_seconds": 60.0, "end_seconds": 180.0},
    {"name": "recovery_silence_1", "start_seconds": 180.0, "end_seconds": 240.0},
    {"name": "dense_activity", "start_seconds": 240.0, "end_seconds": 360.0},
    {"name": "recovery_silence_2", "start_seconds": 360.0, "end_seconds": 420.0},
    {"name": "mixed_activity", "start_seconds": 420.0, "end_seconds": 540.0},
    {"name": "final_silence", "start_seconds": 540.0, "end_seconds": 600.0},
)

# Cry items are intended to exercise inference, post-trigger capture, and Wi-Fi
# upload. Non-cry items exercise wake/listen/inference without an expected ML
# upload. Acoustic behavior must still be confirmed from the device logs.
EVENT_SPECS = (
    (60.0, "non_cry_01", "wake_and_infer"),
    (85.0, "cry_01", "infer_capture_and_upload_if_detected"),
    (110.0, "non_cry_02", "wake_and_infer"),
    (130.0, "cry_02", "infer_capture_and_upload_if_detected"),
    (155.0, "cry_03", "infer_capture_and_upload_if_detected"),
    (240.0, "non_cry_03", "wake_and_infer"),
    (255.0, "non_cry_04", "remain_awake_and_infer"),
    (275.0, "cry_04", "infer_capture_and_upload_if_detected"),
    (292.0, "cry_05", "remain_awake_capture_and_upload_if_detected"),
    (315.0, "non_cry_05", "remain_awake_and_infer"),
    (335.0, "cry_06", "infer_capture_and_upload_if_detected"),
    (420.0, "cry_01", "wake_capture_and_upload_if_detected"),
    (435.0, "cry_02", "remain_awake_capture_and_upload_if_detected"),
    (455.0, "non_cry_01", "remain_awake_and_infer"),
    (475.0, "cry_03", "infer_capture_and_upload_if_detected"),
    (500.0, "non_cry_02", "wake_and_infer"),
    (530.0, "cry_04", "infer_capture_and_upload_if_detected"),
)


def configure_one_minute_smoke_test() -> None:
    """Select a short deterministic profile without changing the locked test."""
    global SCENARIO_ID
    global SCENARIO_DURATION_SECONDS
    global INITIAL_SILENCE_SECONDS
    global FINAL_SILENCE_START_SECONDS
    global PHASES
    global EVENT_SPECS

    SCENARIO_ID = "esp32-power-comparison-smoke-1min-v2"
    SCENARIO_DURATION_SECONDS = 60.0
    INITIAL_SILENCE_SECONDS = 15.0
    FINAL_SILENCE_START_SECONDS = 46.0
    PHASES = (
        {"name": "initial_silence", "start_seconds": 0.0, "end_seconds": 15.0},
        {"name": "non_cry_activity", "start_seconds": 15.0, "end_seconds": 23.0},
        {"name": "recovery_silence", "start_seconds": 23.0, "end_seconds": 36.0},
        {"name": "cry_activity", "start_seconds": 36.0, "end_seconds": 46.0},
        {"name": "final_silence", "start_seconds": 46.0, "end_seconds": 60.0},
    )
    EVENT_SPECS = (
        (15.0, "non_cry_01", "wake_and_infer"),
        (36.0, "cry_01", "wake_capture_and_upload_if_detected"),
    )


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def source_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as source:
        validate_wav_format(path, source)
        return source.getnframes() / source.getframerate()


def validate_wav_format(path: Path, wav_file: wave.Wave_read) -> None:
    received = (
        wav_file.getnchannels(),
        wav_file.getsampwidth(),
        wav_file.getframerate(),
        wav_file.getcomptype(),
    )
    expected = (
        EXPECTED_CHANNELS,
        EXPECTED_SAMPLE_WIDTH,
        EXPECTED_SAMPLE_RATE,
        "NONE",
    )
    if received != expected:
        raise ValueError(
            f"Expected mono PCM16 {EXPECTED_SAMPLE_RATE} Hz WAV, got {received}: {path}"
        )


def collect_sources(dataset_root: Path, label: str) -> list[Path]:
    label_root = dataset_root / label
    if not label_root.is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {label_root}")
    files = sorted(label_root.glob("*.wav"))
    if not files:
        raise FileNotFoundError(f"No WAV files found under {label_root}")
    return files


def stable_rank(path: Path, dataset_root: Path, label: str, seed: int) -> str:
    relative = path.relative_to(dataset_root).as_posix()
    value = f"{SCENARIO_ID}:{seed}:{label}:{relative}".encode()
    return hashlib.sha256(value).hexdigest()


def select_sources(
    dataset_root: Path,
    *,
    label: str,
    count: int,
    seed: int,
) -> list[Path]:
    files = collect_sources(dataset_root, label)
    preferred = [
        dataset_root / label / name for name in PREFERRED_SOURCE_NAMES[label]
    ]
    selected = [path for path in preferred if path.is_file()][:count]
    remaining = [path for path in files if path not in selected]
    if label == "cry":
        remaining = [
            path for path in remaining if path.name.startswith("donateacry_")
        ]
    remaining.sort(key=lambda path: stable_rank(path, dataset_root, label, seed))
    selected.extend(remaining[: count - len(selected)])
    if len(selected) != count:
        raise ValueError(f"Need {count} {label} sources, found {len(selected)}")
    return selected


def create_looped_asset(source_path: Path, target_path: Path, duration: float) -> int:
    with wave.open(str(source_path), "rb") as source:
        validate_wav_format(source_path, source)
        source_frames = source.readframes(source.getnframes())
        frame_width = source.getnchannels() * source.getsampwidth()
        target_frame_count = round(duration * source.getframerate())
        target_byte_count = target_frame_count * frame_width
        if not source_frames:
            raise ValueError(f"Cannot loop an empty WAV: {source_path}")
        repetitions, remainder = divmod(target_byte_count, len(source_frames))
        target_frames = source_frames * repetitions + source_frames[:remainder]
        parameters = source.getparams()._replace(nframes=target_frame_count)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = target_path.with_suffix(".wav.tmp")
    with wave.open(str(temporary_path), "wb") as target:
        target.setparams(parameters)
        target.writeframes(target_frames)
    os.replace(temporary_path, target_path)
    return target_frame_count


def prepare_scenario(
    scenario_dir: Path,
    dataset_root: Path,
    *,
    seed: int,
    volume: float,
) -> dict[str, Any]:
    manifest_path = scenario_dir / MANIFEST_NAME
    if manifest_path.exists():
        raise FileExistsError(
            f"Scenario already exists: {manifest_path}. Reuse it for both runs or "
            "choose a new --scenario-dir."
        )
    if not 0.0 < volume <= 4.0:
        raise ValueError("Playback volume must be greater than zero and at most 4.0")

    required_counts = {"cry": 0, "non_cry": 0}
    for _, sample_id, _ in EVENT_SPECS:
        label, index_text = sample_id.rsplit("_", 1)
        required_counts[label] = max(required_counts[label], int(index_text))
    selected = {
        label: select_sources(dataset_root, label=label, count=count, seed=seed)
        for label, count in required_counts.items()
        if count > 0
    }
    samples: dict[str, dict[str, Any]] = {}
    for label, paths in selected.items():
        duration = 10.0 if label == "cry" else 8.0
        for index, source_path in enumerate(paths, start=1):
            sample_id = f"{label}_{index:02d}"
            asset_relative = Path("assets") / f"{sample_id}.wav"
            asset_path = scenario_dir / asset_relative
            frame_count = create_looped_asset(source_path, asset_path, duration)
            samples[sample_id] = {
                "label": label,
                "source_relative_path": source_path.relative_to(
                    dataset_root
                ).as_posix(),
                "source_sha256": sha256(source_path),
                "source_duration_seconds": source_duration_seconds(source_path),
                "asset_relative_path": asset_relative.as_posix(),
                "asset_sha256": sha256(asset_path),
                "duration_seconds": duration,
                "sample_rate_hz": EXPECTED_SAMPLE_RATE,
                "frames": frame_count,
            }

    events = []
    for index, (offset, sample_id, intended_activity) in enumerate(
        EVENT_SPECS,
        start=1,
    ):
        sample = samples[sample_id]
        events.append(
            {
                "index": index,
                "start_seconds": offset,
                "end_seconds": offset + sample["duration_seconds"],
                "sample_id": sample_id,
                "label": sample["label"],
                "intended_activity": intended_activity,
            }
        )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "scenario_id": SCENARIO_ID,
        "duration_seconds": SCENARIO_DURATION_SECONDS,
        "seed": seed,
        "playback": {
            "player": "afplay",
            "software_volume": volume,
            "rate": 1.0,
        },
        "dataset_root_at_preparation": str(dataset_root),
        "prepared_at_utc": utc_now(),
        "phases": list(PHASES),
        "samples": samples,
        "events": events,
    }
    validate_manifest(manifest, scenario_dir, verify_assets=True)
    scenario_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(canonical_json(manifest), encoding="utf-8")
    return manifest


def load_scenario(scenario_dir: Path) -> dict[str, Any]:
    manifest_path = scenario_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run once with --prepare-only first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest(manifest, scenario_dir, verify_assets=True)
    return manifest


def validate_manifest(
    manifest: dict[str, Any],
    scenario_dir: Path,
    *,
    verify_assets: bool,
) -> None:
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported scenario manifest schema")
    if manifest.get("scenario_id") != SCENARIO_ID:
        raise ValueError("Unexpected scenario identifier")
    if float(manifest.get("duration_seconds", -1)) != SCENARIO_DURATION_SECONDS:
        raise ValueError(
            f"The scenario must last exactly {SCENARIO_DURATION_SECONDS:.0f} seconds"
        )
    if manifest.get("phases") != list(PHASES):
        raise ValueError("The locked scenario phases have changed")

    samples = manifest.get("samples")
    events = manifest.get("events")
    if not isinstance(samples, dict) or not isinstance(events, list):
        raise TypeError("Manifest samples and events must be objects and arrays")
    if len(events) != len(EVENT_SPECS):
        raise ValueError("The locked event count has changed")

    previous_end = 0.0
    for expected_index, (event, expected_spec) in enumerate(
        zip(events, EVENT_SPECS, strict=True),
        start=1,
    ):
        offset, sample_id, intended_activity = expected_spec
        if event.get("index") != expected_index:
            raise ValueError("Event indices must be sequential")
        if (
            float(event.get("start_seconds", -1)) != offset
            or event.get("sample_id") != sample_id
            or event.get("intended_activity") != intended_activity
        ):
            raise ValueError(f"Locked event {expected_index} has changed")
        sample = samples.get(sample_id)
        if not isinstance(sample, dict):
            raise TypeError(f"Missing or invalid sample metadata: {sample_id}")
        if event.get("label") == "cry" and not str(
            sample.get("source_relative_path", "")
        ).startswith("cry/donateacry_"):
            raise ValueError(
                f"Scenario v2 cry sample is not from Donate-a-Cry: {sample_id}"
            )
        start = float(event["start_seconds"])
        end = float(event["end_seconds"])
        expected_end = start + float(sample["duration_seconds"])
        if end != expected_end or start < previous_end:
            raise ValueError(f"Invalid timing for event {expected_index}")
        if end > SCENARIO_DURATION_SECONDS:
            raise ValueError(f"Event {expected_index} exceeds the scenario duration")
        previous_end = end

    if float(events[0]["start_seconds"]) != INITIAL_SILENCE_SECONDS:
        raise ValueError(
            "The scenario initial silence duration has changed: "
            f"expected {INITIAL_SILENCE_SECONDS:.0f} seconds"
        )
    if float(events[-1]["end_seconds"]) != FINAL_SILENCE_START_SECONDS:
        raise ValueError(
            "The scenario final silence start has changed: "
            f"expected {FINAL_SILENCE_START_SECONDS:.0f} seconds"
        )

    if verify_assets:
        for sample_id, sample in samples.items():
            asset_path = scenario_dir / sample["asset_relative_path"]
            if not asset_path.is_file():
                raise FileNotFoundError(f"Missing locked asset: {asset_path}")
            if sha256(asset_path) != sample["asset_sha256"]:
                raise ValueError(f"Asset hash changed: {sample_id}")
            with wave.open(str(asset_path), "rb") as asset:
                validate_wav_format(asset_path, asset)
                duration = asset.getnframes() / asset.getframerate()
            if duration != float(sample["duration_seconds"]):
                raise ValueError(f"Asset duration changed: {sample_id}")


def print_timeline(manifest: dict[str, Any], scenario_dir: Path) -> None:
    print(
        f"Scenario {manifest['scenario_id']}: "
        f"{manifest['duration_seconds']:.0f}s, {len(manifest['events'])} events, "
        f"volume={manifest['playback']['software_volume']:.3f}"
    )
    for phase in manifest["phases"]:
        print(
            f"PHASE {phase['start_seconds']:6.1f}-{phase['end_seconds']:6.1f}s "
            f"{phase['name']}"
        )
    for event in manifest["events"]:
        sample = manifest["samples"][event["sample_id"]]
        print(
            f"EVENT {event['index']:02d} at={event['start_seconds']:6.1f}s "
            f"duration={sample['duration_seconds']:4.1f}s label={event['label']:7s} "
            f"sample={event['sample_id']} activity={event['intended_activity']} "
            f"asset={scenario_dir / sample['asset_relative_path']}"
        )


def resolve_executable(value: str) -> str:
    if "/" in value:
        path = Path(value).expanduser().resolve()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    else:
        resolved = shutil.which(value)
        if resolved:
            return resolved
    raise FileNotFoundError(f"Playback executable not found: {value}")


def wait_until(deadline: float) -> None:
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return
        time.sleep(min(remaining, 1.0))


def emit_log(handle: Any, event: dict[str, Any]) -> None:
    handle.write(json.dumps(event, sort_keys=True) + "\n")
    handle.flush()


class PowerMonitorClient:
    """Capture the INA219 monitor stream and synchronize its run over serial."""

    def __init__(self, port: str, baud: int, log_path: Path) -> None:
        try:
            import serial
        except ImportError as error:
            raise RuntimeError(
                "pyserial is required with --power-monitor-port; install it with "
                "'python -m pip install pyserial'"
            ) from error

        if log_path.exists():
            raise FileExistsError(f"Power-monitor log already exists: {log_path}")
        # Configure the boot/reset control lines before opening the port and keep
        # them inactive afterward. Some USB-UART boards can still reset and
        # briefly re-enumerate on open, so verify that the descriptor remains
        # usable before starting the reader thread.
        self.serial = None
        last_open_error: BaseException | None = None
        for attempt in range(3):
            candidate = serial.Serial()
            candidate.port = port
            candidate.baudrate = baud
            candidate.timeout = 0.1
            candidate.write_timeout = 1.0
            candidate.dtr = False
            candidate.rts = False
            try:
                candidate.open()
                time.sleep(0.5)
                candidate.reset_input_buffer()
                self.serial = candidate
                break
            except (OSError, serial.SerialException) as error:
                last_open_error = error
                if candidate.is_open:
                    candidate.close()
                if attempt < 2:
                    time.sleep(1.0)
        if self.serial is None:
            raise RuntimeError(
                f"Power-monitor serial port did not stabilize: {port}"
            ) from last_open_error
        self.log_handle = log_path.open("x", encoding="utf-8")
        self.messages: queue.Queue[tuple[str, float]] = queue.Queue()
        self.stop_event = threading.Event()
        self.log_lock = threading.Lock()
        self.host_anchor: float | None = None
        self.active_run_id: str | None = None
        self.reader_error: BaseException | None = None
        self.reader = threading.Thread(
            target=self._reader_loop,
            name="ina219-power-monitor-reader",
            daemon=True,
        )
        self.reader.start()

    def _reader_loop(self) -> None:
        try:
            while not self.stop_event.is_set():
                payload = self.serial.readline()
                if not payload:
                    continue
                received_monotonic = time.monotonic()
                line = payload.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                record = {
                    "event": "power_monitor_serial",
                    "wall_time_utc": utc_now(),
                    "host_monotonic": received_monotonic,
                    "host_elapsed_seconds": (
                        received_monotonic - self.host_anchor
                        if self.host_anchor is not None
                        else None
                    ),
                    "line": line,
                }
                with self.log_lock:
                    emit_log(self.log_handle, record)
                if line.startswith(("PMON,ACK,", "PMON,ERROR,", "PMON,STATUS,")):
                    self.messages.put((line, received_monotonic))
        except OSError as error:
            if not self.stop_event.is_set():
                self.reader_error = error

    def _send(self, command: str) -> float:
        sent_monotonic = time.monotonic()
        self.serial.write((command + "\n").encode("ascii"))
        self.serial.flush()
        return sent_monotonic

    def _wait_for(
        self,
        expected_prefix: str,
        error_prefix: str,
        timeout_seconds: float = 5.0,
    ) -> tuple[str, float]:
        deadline = time.monotonic() + timeout_seconds
        while True:
            if self.reader_error is not None:
                raise RuntimeError(
                    "Power-monitor serial reader failed"
                ) from self.reader_error
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(
                    f"Timed out waiting for power monitor response: {expected_prefix}"
                )
            try:
                line, received = self.messages.get(timeout=min(remaining, 0.2))
            except queue.Empty:
                continue
            if line.startswith(expected_prefix):
                return line, received
            if line.startswith(error_prefix):
                raise RuntimeError(f"Power monitor rejected command: {line}")

    def handshake(self, timeout_seconds: float = 8.0) -> str:
        self.serial.reset_input_buffer()
        deadline = time.monotonic() + timeout_seconds
        line = ""
        while time.monotonic() < deadline:
            self._send("PING")
            try:
                line, _ = self._wait_for(
                    "PMON,ACK,PING,",
                    "PMON,ERROR,",
                    timeout_seconds=min(0.75, deadline - time.monotonic()),
                )
                break
            except TimeoutError:
                # The first command can be lost while the USB-UART bridge and
                # firmware console become ready.
                continue
        if not line:
            raise TimeoutError("Power monitor did not respond to PING")
        if line != "PMON,ACK,PING,2":
            raise RuntimeError(f"Unsupported power-monitor protocol: {line}")
        return line

    def wait_for_zero_calibration(
        self,
        timeout_seconds: float = 5.0,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_seconds
        last_status = ""
        while time.monotonic() < deadline:
            status = self.read_status(
                timeout_seconds=min(0.5, deadline - time.monotonic())
            )
            last_status = str(status["status"])
            if status["zero_valid"]:
                return status
            time.sleep(0.1)
        raise RuntimeError(
            "Power monitor has no valid current offset. Its fixed boot offset "
            "should normally be available immediately; send ZERO only when "
            f"performing an explicit bus-off recalibration. Last status: {last_status}"
        )

    def read_status(self, timeout_seconds: float = 1.0) -> dict[str, Any]:
        self._send("STATUS")
        line, _ = self._wait_for(
            "PMON,STATUS,",
            "PMON,ERROR,",
            timeout_seconds=timeout_seconds,
        )
        fields = line.split(",")
        if len(fields) != 9:
            raise RuntimeError(f"Malformed power-monitor STATUS response: {line}")
        return {
            "status": line,
            "active": fields[2] == "ACTIVE",
            "zero_valid": fields[6] == "ZERO_VALID",
            "zero_offset_ma": float(fields[7]),
            "bus_mv": float(fields[8]),
        }

    def require_powered_bus(self, minimum_bus_mv: float = 3000.0) -> dict[str, Any]:
        status = self.read_status()
        if not status["zero_valid"]:
            raise RuntimeError("Power-monitor zero calibration was lost before START")
        if float(status["bus_mv"]) < minimum_bus_mv:
            raise RuntimeError(
                "The measured ESP32-S3 supply is still off: "
                f"INA219 bus={status['bus_mv']:.1f} mV, expected at least "
                f"{minimum_bus_mv:.1f} mV. Turn the MB102 on during the countdown."
            )
        return status

    def start_run(self, run_id: str, scenario_sha256: str) -> dict[str, Any]:
        command = f"START {run_id} {scenario_sha256}"
        sent = self._send(command)
        expected = f"PMON,ACK,START,{run_id},{scenario_sha256},"
        line, received = self._wait_for(expected, "PMON,ERROR,START,")
        anchor = (sent + received) / 2.0
        self.host_anchor = anchor
        self.active_run_id = run_id
        return {
            "ack": line,
            "command_sent_monotonic": sent,
            "ack_received_monotonic": received,
            "host_anchor_monotonic": anchor,
            "round_trip_seconds": received - sent,
            "maximum_alignment_error_seconds": (received - sent) / 2.0,
        }

    def mark(self, event_index: int, label: str) -> None:
        self._send(f"MARK {event_index} {label}")

    def stop_run(self) -> dict[str, Any] | None:
        if self.active_run_id is None:
            return None
        run_id = self.active_run_id
        sent = self._send(f"STOP {run_id}")
        line, received = self._wait_for(
            f"PMON,ACK,STOP,{run_id},",
            "PMON,ERROR,STOP,",
        )
        self.active_run_id = None
        fields = line.split(",")
        if len(fields) != 9:
            raise RuntimeError(f"Malformed power-monitor STOP response: {line}")
        return {
            "ack": line,
            "command_sent_monotonic": sent,
            "ack_received_monotonic": received,
            "round_trip_seconds": received - sent,
            "device_elapsed_us": int(fields[4]),
            "samples": int(fields[5]),
            "charge_mc": float(fields[6]),
            "energy_mj": float(fields[7]),
            "errors": int(fields[8]),
        }

    def close(self) -> None:
        self.stop_event.set()
        self.serial.close()
        self.reader.join(timeout=1.0)
        with self.log_lock:
            self.log_handle.close()


def play_asset(player: str, asset_path: Path, volume: float) -> int:
    process = subprocess.Popen(
        [player, "-v", f"{volume:.3f}", str(asset_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _, stderr = process.communicate()
    except BaseException:
        process.terminate()
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            process.kill()
        raise
    if process.returncode != 0:
        raise RuntimeError(
            f"Playback failed with code {process.returncode}: {stderr.strip()}"
        )
    return process.returncode


def run_scenario(
    manifest: dict[str, Any],
    scenario_dir: Path,
    *,
    variant: str,
    countdown_seconds: float,
    player_value: str,
    power_monitor_port: str | None,
    power_monitor_baud: int,
) -> int:
    if countdown_seconds < 0.0:
        raise ValueError("Countdown must not be negative")
    player = resolve_executable(player_value)
    runs_dir = scenario_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_path = runs_dir / f"{variant}.jsonl"
    if log_path.exists():
        raise FileExistsError(
            f"Run log already exists: {log_path}. Use a fresh scenario directory "
            "instead of overwriting a comparison run."
        )

    power_monitor: PowerMonitorClient | None = None
    power_log_path = runs_dir / f"{variant}-power.jsonl"
    if power_monitor_port is not None:
        power_monitor = PowerMonitorClient(
            power_monitor_port,
            power_monitor_baud,
            power_log_path,
        )
        try:
            handshake = power_monitor.handshake()
            zero_calibration = power_monitor.wait_for_zero_calibration()
        except BaseException:
            power_monitor.close()
            raise
        print(
            f"Power monitor ready port={power_monitor_port} "
            f"baud={power_monitor_baud} response={handshake} "
            f"zero_offset_ma={zero_calibration['zero_offset_ma']:.6f} "
            f"log={power_log_path}",
            flush=True,
        )

    manifest_path = scenario_dir / MANIFEST_NAME
    manifest_sha256 = sha256(manifest_path)
    volume = float(manifest["playback"]["software_volume"])
    caffeinate_path = shutil.which("caffeinate")
    if caffeinate_path:
        subprocess.Popen(
            [caffeinate_path, "-dimsu", "-w", str(os.getpid())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    print(
        f"Run variant={variant} starts in {countdown_seconds:.1f}s. "
        "Keep speaker position, system output volume, and comparator setting fixed."
        + (
            " Keep the MB102 on; its voltage will be checked before TEST_START."
            if power_monitor is not None
            else ""
        ),
        flush=True,
    )
    time.sleep(countdown_seconds)

    with log_path.open("x", encoding="utf-8") as log_handle:
        try:
            if power_monitor is not None:
                prestart_power_status = power_monitor.require_powered_bus()
                power_sync = power_monitor.start_run(variant, manifest_sha256)
                power_sync["prestart_status"] = prestart_power_status
            else:
                power_sync = None
        except BaseException:
            if power_monitor is not None:
                power_monitor.close()
            raise
        started_monotonic = (
            float(power_sync["host_anchor_monotonic"])
            if power_sync is not None
            else time.monotonic()
        )
        emit_log(
            log_handle,
            {
                "event": "scenario_started",
                "wall_time_utc": utc_now(),
                "variant": variant,
                "scenario_id": manifest["scenario_id"],
                "scenario_sha256": manifest_sha256,
                "planned_duration_seconds": SCENARIO_DURATION_SECONDS,
                "player": player,
                "software_volume": volume,
                "power_monitor_port": power_monitor_port,
                "power_monitor_sync": power_sync,
            },
        )
        print(
            f"TEST_START variant={variant} utc={utc_now()} "
            f"duration={SCENARIO_DURATION_SECONDS:.1f}s "
            f"manifest_sha256={manifest_sha256}",
            flush=True,
        )
        maximum_start_drift = 0.0
        completed_events = 0
        power_summary = None
        try:
            for event in manifest["events"]:
                planned_start = float(event["start_seconds"])
                wait_until(started_monotonic + planned_start)
                actual_start = time.monotonic() - started_monotonic
                start_drift = actual_start - planned_start
                maximum_start_drift = max(maximum_start_drift, abs(start_drift))
                sample = manifest["samples"][event["sample_id"]]
                asset_path = scenario_dir / sample["asset_relative_path"]
                print(
                    f"PLAY index={event['index']:02d} planned={planned_start:.3f}s "
                    f"actual={actual_start:.3f}s drift={start_drift:+.3f}s "
                    f"label={event['label']} sample={event['sample_id']}",
                    flush=True,
                )
                emit_log(
                    log_handle,
                    {
                        "event": "playback_started",
                        "wall_time_utc": utc_now(),
                        "index": event["index"],
                        "label": event["label"],
                        "sample_id": event["sample_id"],
                        "planned_start_seconds": planned_start,
                        "actual_start_seconds": actual_start,
                        "start_drift_seconds": start_drift,
                        "asset_sha256": sample["asset_sha256"],
                    },
                )
                if power_monitor is not None:
                    power_monitor.mark(event["index"], event["label"])
                play_asset(player, asset_path, volume)
                actual_end = time.monotonic() - started_monotonic
                completed_events += 1
                emit_log(
                    log_handle,
                    {
                        "event": "playback_finished",
                        "wall_time_utc": utc_now(),
                        "index": event["index"],
                        "sample_id": event["sample_id"],
                        "actual_end_seconds": actual_end,
                        "actual_playback_seconds": actual_end - actual_start,
                    },
                )
            wait_until(started_monotonic + SCENARIO_DURATION_SECONDS)
            elapsed = time.monotonic() - started_monotonic
            if power_monitor is not None:
                power_summary = power_monitor.stop_run()
        except BaseException as error:
            power_stop_error = None
            if power_monitor is not None:
                try:
                    power_monitor.stop_run()
                except (OSError, RuntimeError, ValueError) as stop_error:
                    power_stop_error = f"{type(stop_error).__name__}: {stop_error}"
            emit_log(
                log_handle,
                {
                    "event": "scenario_aborted",
                    "wall_time_utc": utc_now(),
                    "elapsed_seconds": time.monotonic() - started_monotonic,
                    "completed_events": completed_events,
                    "error": f"{type(error).__name__}: {error}",
                    "power_monitor_stop_error": power_stop_error,
                },
            )
            if power_monitor is not None:
                power_monitor.close()
            raise

        timing_valid = (
            maximum_start_drift <= MAX_START_DRIFT_SECONDS
            and abs(elapsed - SCENARIO_DURATION_SECONDS) <= MAX_START_DRIFT_SECONDS
        )
        power_measurement_valid = (
            power_summary is None or int(power_summary["errors"]) == 0
        )
        test_valid = timing_valid and power_measurement_valid
        emit_log(
            log_handle,
            {
                "event": "scenario_finished",
                "wall_time_utc": utc_now(),
                "elapsed_seconds": elapsed,
                "completed_events": completed_events,
                "maximum_start_drift_seconds": maximum_start_drift,
                "timing_valid": timing_valid,
                "power_measurement_valid": power_measurement_valid,
                "test_valid": test_valid,
                "power_monitor_summary": power_summary,
            },
        )
    if power_monitor is not None:
        power_monitor.close()
    print(
        f"TEST_END variant={variant} elapsed={elapsed:.3f}s "
        f"max_start_drift={maximum_start_drift:.3f}s "
        f"timing_valid={str(timing_valid).lower()} "
        f"power_measurement_valid={str(power_measurement_valid).lower()} "
        f"test_valid={str(test_valid).lower()} log={log_path}",
        flush=True,
    )
    return 0 if test_valid else 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Prepare once, then reuse the same directory for both firmware variants:

  %(prog)s --scenario-dir ./esp32-power-10min --prepare-only
  %(prog)s --scenario-dir ./esp32-power-10min --variant always-on
  %(prog)s --scenario-dir ./esp32-power-10min --variant low-power
  %(prog)s --scenario-dir ./esp32-power-smoke-1min --smoke-test --variant low-power
""",
    )
    parser.add_argument(
        "--scenario-dir",
        type=Path,
        required=True,
        help="Directory containing the locked manifest, prepared WAV assets, and run logs",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Normalized dataset root used only when preparing a new scenario",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help=f"Deterministic source-selection seed (new scenario default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--volume",
        type=float,
        help=f"Locked afplay software volume (new scenario default: {DEFAULT_VOLUME})",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Use the locked 60-second hardware smoke-test profile",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Create or validate the locked scenario without starting playback",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print and validate the timeline without waiting or playing audio",
    )
    parser.add_argument(
        "--variant",
        choices=("always-on", "low-power"),
        help="Firmware variant under test; required for an actual playback run",
    )
    parser.add_argument(
        "--countdown-seconds",
        type=float,
        default=10.0,
        help="Setup countdown before the measured 600-second timeline begins",
    )
    parser.add_argument(
        "--player",
        default="afplay",
        help="Audio playback executable (the scenario is validated with macOS afplay)",
    )
    parser.add_argument(
        "--power-monitor-port",
        help="Optional ESP32-WROOM32 INA219 USB serial port for synchronized capture",
    )
    parser.add_argument(
        "--power-monitor-baud",
        type=int,
        default=115200,
        help="INA219 monitor serial baud rate",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.smoke_test:
        configure_one_minute_smoke_test()
    scenario_dir = args.scenario_dir.expanduser().resolve()
    manifest_path = scenario_dir / MANIFEST_NAME
    if manifest_path.exists():
        manifest = load_scenario(scenario_dir)
        if args.volume is not None and args.volume != float(
            manifest["playback"]["software_volume"]
        ):
            raise ValueError(
                "--volume differs from the locked manifest. Use the same scenario "
                "directory unchanged for both variants."
            )
        if args.seed is not None and args.seed != int(manifest["seed"]):
            raise ValueError(
                "--seed differs from the locked manifest. Use the same scenario "
                "directory unchanged for both variants."
            )
        action = "Validated"
    else:
        manifest = prepare_scenario(
            scenario_dir,
            args.dataset_root.expanduser().resolve(),
            seed=DEFAULT_SEED if args.seed is None else args.seed,
            volume=DEFAULT_VOLUME if args.volume is None else args.volume,
        )
        action = "Prepared"
    print(f"{action} locked scenario: {manifest_path}")
    print_timeline(manifest, scenario_dir)
    if args.prepare_only or args.dry_run:
        return 0
    if args.variant is None:
        raise ValueError("--variant is required for an actual playback run")
    return run_scenario(
        manifest,
        scenario_dir,
        variant=args.variant,
        countdown_seconds=args.countdown_seconds,
        player_value=args.player,
        power_monitor_port=args.power_monitor_port,
        power_monitor_baud=args.power_monitor_baud,
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130) from None
