#!/usr/bin/env python3
import argparse
import datetime as dt
import json
import pathlib
import re
from typing import Any


PLAYBACK_START_RE = re.compile(
    r"START index=(?P<index>\d+) label=(?P<label>\w+) time=(?P<time>\d\d:\d\d:\d\d) "
    r"duration=(?P<duration>[0-9.]+)s file=(?P<file>.+)"
)
TIMESTAMPED_LINE_RE = re.compile(
    r"(?P<wall_time>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{6}) (?P<message>.*)"
)
CAPTURE_VERIFY_RE = re.compile(
    r"I \((?P<ms>\d+)\) audio_dsp_cascade: Capture verify pass=(?P<passed>[01]) "
    r"pass_count=(?P<pass_count>\d+) best_window=(?P<best_window>-?\d+) "
    r"tail_activity=(?P<tail_activity>[0-9.]+) best_score=(?P<best_score>[0-9.]+) "
    r"best_filtered_rms=(?P<best_filtered_rms>[0-9.]+) best_acf=(?P<best_acf>[0-9.]+)"
    r"(?: best_zcr=(?P<best_zcr>[0-9.]+) best_f0=(?P<best_f0>[0-9.]+) "
    r"best_centroid=(?P<best_centroid>[0-9.]+) best_harmonic=(?P<best_harmonic>[0-9.]+) "
    r"best_cry_band=(?P<best_cry_band>[0-9.]+))?"
)
UPLOAD_RE = re.compile(
    r"I \((?P<ms>\d+)\) audio_dsp_cascade: Uploading trigger clip (?P<sequence>\d+) "
    r"score=(?P<trigger_score>[0-9.]+) threshold="
)


def parse_playback_log(path: pathlib.Path, date: dt.date) -> list[dict[str, Any]]:
    clips: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        match = PLAYBACK_START_RE.match(line)
        if not match:
            continue
        start = dt.datetime.strptime(
            f"{date.isoformat()} {match.group('time')}", "%Y-%m-%d %H:%M:%S"
        )
        duration_seconds = float(match.group("duration"))
        clips.append(
            {
                "index": int(match.group("index")),
                "label": match.group("label"),
                "path": match.group("file"),
                "start": start,
                "end": start + dt.timedelta(seconds=duration_seconds),
                "duration_seconds": duration_seconds,
            }
        )
    return clips


def parse_serial_log(path: pathlib.Path) -> tuple[list[dict[str, Any]], bool]:
    events: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None
    has_wall_clock = False

    for raw_line in path.read_text(errors="replace").splitlines():
        line = raw_line
        wall_time: dt.datetime | None = None
        timestamped_match = TIMESTAMPED_LINE_RE.match(raw_line)
        if timestamped_match:
            has_wall_clock = True
            wall_time = dt.datetime.strptime(
                timestamped_match.group("wall_time"), "%Y-%m-%d %H:%M:%S.%f"
            )
            line = timestamped_match.group("message")

        verify_match = CAPTURE_VERIFY_RE.match(line)
        if verify_match:
            pending = {
                "ms": int(verify_match.group("ms")),
                "wall_time": wall_time,
                "verify_passed": verify_match.group("passed") == "1",
                "pass_count": int(verify_match.group("pass_count")),
                "best_window": int(verify_match.group("best_window")),
                "tail_activity": float(verify_match.group("tail_activity")),
                "best_score": float(verify_match.group("best_score")),
                "best_filtered_rms": float(verify_match.group("best_filtered_rms")),
                "best_acf": float(verify_match.group("best_acf")),
                "best_zcr": float(verify_match.group("best_zcr") or 0.0),
                "best_f0": float(verify_match.group("best_f0") or 0.0),
                "best_centroid": float(verify_match.group("best_centroid") or 0.0),
                "best_harmonic": float(verify_match.group("best_harmonic") or 0.0),
                "best_cry_band": float(verify_match.group("best_cry_band") or 0.0),
                "sent": False,
                "sequence": None,
                "trigger_score": None,
            }
            continue

        upload_match = UPLOAD_RE.match(line)
        if upload_match and pending is not None and pending["verify_passed"]:
            pending["sent"] = True
            pending["sequence"] = int(upload_match.group("sequence"))
            pending["trigger_score"] = float(upload_match.group("trigger_score"))
            if pending["wall_time"] is None:
                pending["ms"] = int(upload_match.group("ms"))
            events.append(pending)
            pending = None
            continue

        if "STATUS:CLIP_VERIFICATION_FAILED" in line and pending is not None:
            events.append(pending)
            pending = None

    return events, has_wall_clock


def derive_wall_clock_from_receiver(
    run_dir: pathlib.Path, events: list[dict[str, Any]]
) -> None:
    sequence_to_ms = {
        event["sequence"]: float(event["ms"]) / 1000.0
        for event in events
        if event["sent"] and event["sequence"] is not None
    }
    if not sequence_to_ms:
        return

    offsets: list[float] = []
    for metadata_path in sorted((run_dir / "captures").glob("trigger-*.json")):
        metadata = json.loads(metadata_path.read_text())
        sequence = int(metadata["sequence"])
        if sequence not in sequence_to_ms:
            continue
        timestamp_token = "".join(metadata_path.stem.split("-")[-2:])
        timestamp = dt.datetime.strptime(timestamp_token, "%Y%m%d%H%M%S")
        offsets.append(timestamp.timestamp() - sequence_to_ms[sequence])

    if not offsets:
        return

    offset = sum(offsets) / len(offsets)
    for event in events:
        event["wall_time"] = dt.datetime.fromtimestamp(offset + (float(event["ms"]) / 1000.0))


def assign_events_to_clips(
    clips: list[dict[str, Any]], events: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    for clip in clips:
        clip["sent_events"] = 0
        clip["verify_fail_events"] = 0

    for event in events:
        event["clip_index"] = None
        event["clip_label"] = None
        wall_time = event.get("wall_time")
        if wall_time is None:
            continue

        source_time = wall_time - dt.timedelta(seconds=2)
        match: dict[str, Any] | None = None
        for clip in clips:
            if clip["start"] <= source_time <= clip["end"]:
                match = clip
                break

        if match is None:
            recent = [
                clip
                for clip in clips
                if clip["end"] <= source_time
                and (source_time - clip["end"]).total_seconds() <= 5.0
            ]
            if recent:
                match = recent[-1]

        if match is None:
            continue

        event["clip_index"] = match["index"]
        event["clip_label"] = match["label"]
        if event["sent"]:
            match["sent_events"] += 1
        else:
            match["verify_fail_events"] += 1

    return clips


def summarize(clips: list[dict[str, Any]]) -> dict[str, Any]:
    cry_total = sum(1 for clip in clips if clip["label"] == "cry")
    cry_detected = sum(
        1 for clip in clips if clip["label"] == "cry" and clip["sent_events"] > 0
    )
    non_cry_total = sum(1 for clip in clips if clip["label"] == "non_cry")
    non_cry_false_positive_clips = sum(
        1 for clip in clips if clip["label"] == "non_cry" and clip["sent_events"] > 0
    )
    return {
        "cry_total": cry_total,
        "cry_detected": cry_detected,
        "cry_recall": (cry_detected / cry_total) if cry_total else 0.0,
        "non_cry_total": non_cry_total,
        "non_cry_false_positive_clips": non_cry_false_positive_clips,
        "non_cry_false_positive_rate": (
            non_cry_false_positive_clips / non_cry_total if non_cry_total else 0.0
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze a live playback/serial/capture run and map trigger decisions back to clips."
    )
    parser.add_argument("run_dir", help="Live run directory containing playback.log and serial.log")
    parser.add_argument(
        "--date",
        default=dt.date.today().isoformat(),
        help="Playback date in YYYY-MM-DD format when playback.log lacks a date",
    )
    args = parser.parse_args()

    run_dir = pathlib.Path(args.run_dir).expanduser().resolve()
    playback_log = run_dir / "playback.log"
    serial_log = run_dir / "serial.log"
    clips = parse_playback_log(playback_log, dt.date.fromisoformat(args.date))
    events, has_wall_clock = parse_serial_log(serial_log)
    if not has_wall_clock:
        derive_wall_clock_from_receiver(run_dir, events)

    assign_events_to_clips(clips, events)
    summary = summarize(clips)

    print(json.dumps({"summary": summary, "clips": clips, "events": events}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
