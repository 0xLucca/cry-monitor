#!/usr/bin/env python3
"""Download and curate external hard-negative audio for raspberry_binary_v2.

The original archives are downloaded from authoritative mirrors, verified against
published checksums, and processed incrementally. Only normalized, labelled source
clips needed by the dataset builder are retained; temporary multi-gigabyte archives
and WebDataset shards are removed after successful verification and extraction.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import subprocess
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000
CLIP_SAMPLES = 2 * SAMPLE_RATE
VOCALSOUND_RECORD = 1_464_9751
DESED_RECORD = 14_722_921
SPEECH_COMMANDS_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/data/"
    "speech_commands_v0.02.tar.gz"
)
SPEECH_COMMANDS_MD5 = "6b74f3901214cb2c2934e98196829835"
CATALOG_FIELDS = [
    "example_id",
    "audio_path",
    "split",
    "category",
    "group_id",
    "source_recording_id",
    "source_member",
    "source_archive",
    "source_archive_md5",
    "source_url",
    "license",
    "duration_s",
    "event_labels",
    "prepared_sha256",
]


def stable_id(*parts: object, length: int = 24) -> str:
    value = "\x1f".join(str(part) for part in parts)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def stable_rank(*parts: object) -> str:
    return hashlib.sha256(
        "\x1f".join(str(part) for part in parts).encode("utf-8")
    ).hexdigest()


def digest(path: Path, algorithm: str = "sha256") -> str:
    result = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def download(url: str, destination: Path, expected_md5: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and digest(destination, "md5") == expected_md5:
        print(f"Verified cached download: {destination.name}", flush=True)
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    command = [
        "curl",
        "-fL",
        "--retry",
        "8",
        "--retry-delay",
        "3",
        "--continue-at",
        "-",
        url,
        "--output",
        str(partial),
    ]
    print(f"Downloading {destination.name}", flush=True)
    subprocess.run(command, check=True)
    actual = digest(partial, "md5")
    if actual != expected_md5:
        raise ValueError(
            f"MD5 mismatch for {destination.name}: {actual} != {expected_md5}"
        )
    partial.replace(destination)


def zenodo_record(record_id: int) -> dict[str, Any]:
    payload = subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "8",
            "--retry-delay",
            "3",
            f"https://zenodo.org/api/records/{record_id}",
        ]
    )
    return json.loads(payload)


def read_wave_bytes(payload: bytes) -> tuple[np.ndarray, int]:
    waveform, sample_rate = sf.read(
        io.BytesIO(payload),
        dtype="float32",
        always_2d=False,
    )
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    return np.asarray(waveform, dtype=np.float32), int(sample_rate)


def resample(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == SAMPLE_RATE:
        return waveform.astype(np.float32, copy=False)
    divisor = math.gcd(sample_rate, SAMPLE_RATE)
    return resample_poly(
        waveform,
        SAMPLE_RATE // divisor,
        sample_rate // divisor,
    ).astype(np.float32)


def write_pcm16(path: Path, waveform: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        path,
        np.clip(waveform, -1.0, 1.0),
        SAMPLE_RATE,
        subtype="PCM_16",
    )
    return digest(path)


def load_partial(path: Path) -> tuple[list[dict[str, str]], set[str]]:
    if not path.is_file():
        return [], set()
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows, {row["example_id"] for row in rows}


def append_partial(path: Path, row: dict[str, Any]) -> None:
    exists = path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CATALOG_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def load_processed_shards(root: Path) -> set[str]:
    path = root / "processed_shards.txt"
    if not path.is_file():
        return set()
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def mark_shard_processed(root: Path, key: str) -> None:
    with (root / "processed_shards.txt").open("a", encoding="utf-8") as handle:
        handle.write(key + "\n")


def finalize_catalog(root: Path, partial: Path, source_name: str) -> dict[str, Any]:
    rows, _ = load_partial(partial)
    deduplicated = {row["example_id"]: row for row in rows}
    rows = sorted(
        deduplicated.values(),
        key=lambda row: (
            row["split"],
            row["category"],
            row["group_id"],
            row["example_id"],
        ),
    )
    catalog = root / "catalog.csv"
    with catalog.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CATALOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    counts = Counter(f"{row['split']}:{row['category']}" for row in rows)
    summary = {
        "source": source_name,
        "rows": len(rows),
        "groups": len({row["group_id"] for row in rows}),
        "counts": dict(sorted(counts.items())),
        "sample_rate_hz": SAMPLE_RATE,
        "clip_duration_s": 2.0,
    }
    (root / "source_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    partial.unlink(missing_ok=True)
    (root / "processed_shards.txt").unlink(missing_ok=True)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def completed_summary(root: Path) -> dict[str, Any] | None:
    catalog = root / "catalog.csv"
    summary_path = root / "source_summary.json"
    partial = root / "catalog.partial.csv"
    if not catalog.is_file() or not summary_path.is_file() or partial.exists():
        return None
    with catalog.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    missing = [
        row["audio_path"]
        for row in rows
        if not (root / row["audio_path"]).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Completed catalog under {root} references {len(missing)} missing files"
        )
    result = json.loads(summary_path.read_text(encoding="utf-8"))
    print(f"Using completed curated source: {root}", flush=True)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return result


def tar_pairs(archive: tarfile.TarFile) -> Iterable[tuple[str, bytes, dict[str, Any]]]:
    members = {member.name: member for member in archive.getmembers()}
    for name in sorted(members):
        if not name.endswith(".json"):
            continue
        wave_name = name[:-5] + ".wav"
        if wave_name not in members:
            raise ValueError(f"Missing WAV pair for {name}")
        metadata_handle = archive.extractfile(members[name])
        wave_handle = archive.extractfile(members[wave_name])
        if metadata_handle is None or wave_handle is None:
            raise ValueError(f"Could not read WebDataset pair {name}")
        yield name[:-5], wave_handle.read(), json.load(metadata_handle)


def prepare_vocalsound(root: Path, downloads: Path) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    completed_result = completed_summary(root)
    if completed_result is not None:
        return completed_result
    partial = root / "catalog.partial.csv"
    _, completed = load_partial(partial)
    processed_shards = load_processed_shards(root)
    record = zenodo_record(VOCALSOUND_RECORD)
    files = sorted(record["files"], key=lambda item: item["key"])
    for shard_index, item in enumerate(files, start=1):
        key = item["key"]
        match = re.fullmatch(r"wds-audio-(train|valid|test)-\d+\.tar", key)
        if not match:
            continue
        if key in processed_shards:
            print(f"Skipping completed VocalSound shard: {key}", flush=True)
            continue
        split = {"valid": "val"}.get(match.group(1), match.group(1))
        expected_md5 = item["checksum"].split(":", 1)[1]
        shard = downloads / key
        download(item["links"]["self"], shard, expected_md5)
        with tarfile.open(shard, "r:") as archive:
            for source_id, wave_bytes, metadata in tar_pairs(archive):
                category = str(metadata["label"])
                example_id = stable_id("vocalsound", split, source_id)
                if example_id in completed:
                    continue
                waveform, sample_rate = read_wave_bytes(wave_bytes)
                waveform = resample(waveform, sample_rate)
                if len(waveform) < CLIP_SAMPLES:
                    continue
                start = max(0, (len(waveform) - CLIP_SAMPLES) // 2)
                waveform = waveform[start : start + CLIP_SAMPLES]
                speaker_id = source_id.split("_", 1)[0]
                relative = Path("audio") / split / category / f"{example_id}.wav"
                prepared_sha = write_pcm16(root / relative, waveform)
                row = {
                    "example_id": example_id,
                    "audio_path": relative.as_posix(),
                    "split": split,
                    "category": category,
                    "group_id": f"vocalsound:speaker:{speaker_id}",
                    "source_recording_id": source_id,
                    "source_member": f"{source_id}.wav",
                    "source_archive": key,
                    "source_archive_md5": expected_md5,
                    "source_url": item["links"]["self"],
                    "license": "CC-BY-4.0",
                    "duration_s": "2.0",
                    "event_labels": category,
                    "prepared_sha256": prepared_sha,
                }
                append_partial(partial, row)
                completed.add(example_id)
        mark_shard_processed(root, key)
        processed_shards.add(key)
        shard.unlink(missing_ok=True)
        print(
            f"VocalSound shards processed: {shard_index}/{len(files)}; "
            f"eligible clips: {len(completed)}",
            flush=True,
        )
    return finalize_catalog(root, partial, "VocalSound")


def overlap(onset: float, offset: float, start: float, end: float) -> float:
    return max(0.0, min(offset, end) - max(onset, start))


def desed_group(source_id: str) -> str:
    match = re.match(r"(.+)_\d+_000_\d+_000$", source_id)
    return match.group(1) if match else source_id


def prepare_desed(root: Path, downloads: Path) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    completed_result = completed_summary(root)
    if completed_result is not None:
        return completed_result
    partial = root / "catalog.partial.csv"
    _, completed = load_partial(partial)
    processed_shards = load_processed_shards(root)
    record = zenodo_record(DESED_RECORD)
    files = sorted(record["files"], key=lambda item: item["key"])
    for shard_index, item in enumerate(files, start=1):
        key = item["key"]
        match = re.fullmatch(r"wds-audio-(train|eval)-\d+\.tar", key)
        if not match:
            continue
        if key in processed_shards:
            print(f"Skipping completed DESED shard: {key}", flush=True)
            continue
        expected_md5 = item["checksum"].split(":", 1)[1]
        shard = downloads / key
        download(item["links"]["self"], shard, expected_md5)
        with tarfile.open(shard, "r:") as archive:
            for source_id, wave_bytes, metadata in tar_pairs(archive):
                group = desed_group(source_id)
                if match.group(1) == "train":
                    split = "train"
                else:
                    split = (
                        "val"
                        if int(stable_rank("desed-eval", group), 16) % 2 == 0
                        else "test"
                    )
                waveform, sample_rate = read_wave_bytes(wave_bytes)
                waveform = resample(waveform, sample_rate)
                if len(waveform) < CLIP_SAMPLES:
                    continue
                duration = len(waveform) / SAMPLE_RATE
                starts = [
                    float(value)
                    for value in np.arange(0.0, duration - 2.0 + 1e-6, 2.0)
                ]
                events = [
                    {
                        "onset": float(event["onset"]),
                        "offset": float(event["offset"]),
                        "label": str(event["label"]),
                    }
                    for event in metadata.values()
                ]
                candidates = []
                for start_s in starts:
                    speech = sum(
                        overlap(event["onset"], event["offset"], start_s, start_s + 2)
                        for event in events
                        if event["label"] == "Speech"
                    )
                    domestic = sum(
                        overlap(event["onset"], event["offset"], start_s, start_s + 2)
                        for event in events
                        if event["label"] != "Speech"
                    )
                    labels = sorted(
                        {
                            event["label"]
                            for event in events
                            if overlap(
                                event["onset"], event["offset"], start_s, start_s + 2
                            )
                            > 0
                        }
                    )
                    candidates.append((start_s, speech, domestic, labels))
                selected: list[tuple[float, float, float, list[str]]] = []
                speech_candidates = [item for item in candidates if item[1] >= 0.25]
                if speech_candidates:
                    selected.append(
                        max(speech_candidates, key=lambda item: (item[1], item[2]))
                    )
                domestic_candidates = [
                    item
                    for item in candidates
                    if item[2] >= 0.25
                    and (not selected or item[0] != selected[0][0])
                ]
                if domestic_candidates:
                    selected.append(
                        max(domestic_candidates, key=lambda item: (item[2], item[1]))
                    )
                if len(selected) < 2:
                    remaining = [
                        item
                        for item in candidates
                        if all(item[0] != chosen[0] for chosen in selected)
                    ]
                    remaining.sort(
                        key=lambda item: stable_rank("desed-window", source_id, item[0])
                    )
                    selected.extend(remaining[: 2 - len(selected)])
                for start_s, speech_s, _, labels in selected:
                    example_id = stable_id("desed", split, source_id, start_s)
                    if example_id in completed:
                        continue
                    start_sample = round(start_s * SAMPLE_RATE)
                    clip = waveform[start_sample : start_sample + CLIP_SAMPLES]
                    category = "speech" if speech_s >= 0.25 else "domestic_sound"
                    relative = Path("audio") / split / category / f"{example_id}.wav"
                    prepared_sha = write_pcm16(root / relative, clip)
                    row = {
                        "example_id": example_id,
                        "audio_path": relative.as_posix(),
                        "split": split,
                        "category": category,
                        "group_id": f"desed:youtube:{group}",
                        "source_recording_id": source_id,
                        "source_member": f"{source_id}.wav@{start_s:.3f}",
                        "source_archive": key,
                        "source_archive_md5": expected_md5,
                        "source_url": item["links"]["self"],
                        "license": "CC-BY-4.0",
                        "duration_s": "2.0",
                        "event_labels": "|".join(labels) or "unlabelled_ambient",
                        "prepared_sha256": prepared_sha,
                    }
                    append_partial(partial, row)
                    completed.add(example_id)
        mark_shard_processed(root, key)
        processed_shards.add(key)
        shard.unlink(missing_ok=True)
        print(
            f"DESED shards processed: {shard_index}/{len(files)}; "
            f"curated clips: {len(completed)}",
            flush=True,
        )
    return finalize_catalog(root, partial, "DESED")


def speech_relative(name: str) -> str:
    parts = Path(name).parts
    if parts and parts[0] == "speech_commands_v0.02":
        return Path(*parts[1:]).as_posix()
    return Path(*parts).as_posix()


def read_tar_text(archive: tarfile.TarFile, suffix: str) -> set[str]:
    member = next(
        member for member in archive.getmembers() if member.name.endswith(suffix)
    )
    handle = archive.extractfile(member)
    if handle is None:
        raise ValueError(f"Could not read {member.name}")
    return {
        line.strip()
        for line in handle.read().decode("utf-8").splitlines()
        if line.strip()
    }


def prepare_one_second_command(payload: bytes) -> np.ndarray:
    waveform, sample_rate = read_wave_bytes(payload)
    waveform = resample(waveform, sample_rate)
    if len(waveform) >= SAMPLE_RATE:
        return waveform[:SAMPLE_RATE]
    return np.pad(waveform, (0, SAMPLE_RATE - len(waveform)))


def build_speech_pairs(
    entries: list[tuple[str, tarfile.TarInfo]],
    validation: set[str],
    testing: set[str],
) -> dict[str, list[tuple[str, str, str, str, str]]]:
    by_split_speaker: defaultdict[tuple[str, str], list[str]] = defaultdict(list)
    for relative, _ in entries:
        if relative.startswith("_background_noise_/"):
            continue
        parts = Path(relative).parts
        if len(parts) != 2:
            continue
        word, filename = parts
        speaker = filename.split("_nohash_", 1)[0]
        split = "val" if relative in validation else "test" if relative in testing else "train"
        by_split_speaker[(split, speaker)].append(relative)
    speaker_splits: defaultdict[str, set[str]] = defaultdict(set)
    for split, speaker in by_split_speaker:
        speaker_splits[speaker].add(split)
    crossing = {speaker: splits for speaker, splits in speaker_splits.items() if len(splits) > 1}
    if crossing:
        raise ValueError(f"Speech Commands speaker leakage detected: {len(crossing)} speakers")

    # The official validation/test partitions contain fewer speaker-disjoint
    # two-utterance pairs than their raw file counts suggest.
    limits = {"train": 3500, "val": 450, "test": 450}
    pairs: dict[str, list[tuple[str, str, str, str, str]]] = {}
    for split in ("train", "val", "test"):
        candidates = []
        for (entry_split, speaker), relatives in by_split_speaker.items():
            if entry_split != split:
                continue
            ordered = sorted(
                relatives,
                key=lambda relative: stable_rank("speech-command", speaker, relative),
            )
            used: set[str] = set()
            speaker_pairs = 0
            for first in ordered:
                if first in used:
                    continue
                first_word = Path(first).parts[0]
                second = next(
                    (
                        candidate
                        for candidate in ordered
                        if candidate not in used
                        and candidate != first
                        and Path(candidate).parts[0] != first_word
                    ),
                    None,
                )
                if second is None:
                    continue
                used.update((first, second))
                pair_id = stable_id("speech-commands-v2", split, speaker, first, second)
                category = f"{first_word}+{Path(second).parts[0]}"
                candidates.append((pair_id, speaker, first, second, category))
                speaker_pairs += 1
                if speaker_pairs >= 2:
                    break
        candidates.sort(key=lambda item: stable_rank("speech-pair", item[0]))
        pairs[split] = candidates[: limits[split]]
        if len(pairs[split]) < limits[split]:
            raise ValueError(
                f"Only {len(pairs[split])} Speech Commands pairs for {split}; "
                f"expected {limits[split]}"
            )
    return pairs


def prepare_speech_commands(root: Path, downloads: Path) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    completed_result = completed_summary(root)
    if completed_result is not None:
        return completed_result
    partial = root / "catalog.partial.csv"
    _, completed = load_partial(partial)
    archive_path = downloads / "speech_commands_v0.02.tar.gz"
    download(SPEECH_COMMANDS_URL, archive_path, SPEECH_COMMANDS_MD5)
    with tarfile.open(archive_path, "r:gz") as archive:
        members = [
            (speech_relative(member.name), member)
            for member in archive.getmembers()
            if member.isfile() and member.name.endswith(".wav")
        ]
        validation = read_tar_text(archive, "validation_list.txt")
        testing = read_tar_text(archive, "testing_list.txt")
        pairs = build_speech_pairs(members, validation, testing)
        selected_relatives = {
            relative
            for split_pairs in pairs.values()
            for _, _, first, second, _ in split_pairs
            for relative in (first, second)
        }
        member_by_relative = dict(members)
        selected_audio: dict[str, np.ndarray] = {}
        selected_members = sorted(
            (member_by_relative[relative] for relative in selected_relatives),
            key=lambda member: member.offset_data,
        )
        for index, member in enumerate(selected_members, start=1):
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError(f"Could not read {member.name}")
            selected_audio[speech_relative(member.name)] = prepare_one_second_command(
                handle.read()
            )
            if index % 1000 == 0 or index == len(selected_members):
                print(
                    f"Speech Commands utterances read: "
                    f"{index}/{len(selected_members)}",
                    flush=True,
                )
        for split, split_pairs in pairs.items():
            for pair_id, speaker, first, second, category in split_pairs:
                if pair_id in completed:
                    continue
                clip = np.concatenate((selected_audio[first], selected_audio[second]))
                relative = Path("audio") / split / "speech" / f"{pair_id}.wav"
                prepared_sha = write_pcm16(root / relative, clip)
                row = {
                    "example_id": pair_id,
                    "audio_path": relative.as_posix(),
                    "split": split,
                    "category": "speech",
                    "group_id": f"speech_commands:speaker:{speaker}",
                    "source_recording_id": f"{first}|{second}",
                    "source_member": f"{first}|{second}",
                    "source_archive": archive_path.name,
                    "source_archive_md5": SPEECH_COMMANDS_MD5,
                    "source_url": SPEECH_COMMANDS_URL,
                    "license": "CC-BY-4.0",
                    "duration_s": "2.0",
                    "event_labels": category,
                    "prepared_sha256": prepared_sha,
                }
                append_partial(partial, row)
                completed.add(pair_id)
    archive_path.unlink(missing_ok=True)
    return finalize_catalog(root, partial, "Speech Commands v0.02")


def main() -> None:
    model_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets-root",
        type=Path,
        default=model_root.parent / "datasets",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=("vocalsound", "speech_commands", "desed"),
        default=("vocalsound", "speech_commands", "desed"),
    )
    args = parser.parse_args()
    downloads = args.datasets_root / ".downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    results = {}
    if "vocalsound" in args.sources:
        results["vocalsound"] = prepare_vocalsound(
            args.datasets_root / "vocalsound_source",
            downloads / "vocalsound",
        )
    if "speech_commands" in args.sources:
        results["speech_commands"] = prepare_speech_commands(
            args.datasets_root / "speech_commands_v2_source",
            downloads / "speech_commands",
        )
    if "desed" in args.sources:
        results["desed"] = prepare_desed(
            args.datasets_root / "desed_wds_source",
            downloads / "desed",
        )
    print(json.dumps(results, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
