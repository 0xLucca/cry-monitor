#!/usr/bin/env python3
"""Precompute resumable YAMNet embedding shards for the E1 dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


DEFAULT_YAMNET_HANDLE = "https://tfhub.dev/google/yamnet/1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_trimmed_waveform(
    audio_path: Path,
    valid_duration_s: float,
    tensorflow: object,
) -> object:
    audio_bytes = tensorflow.io.read_file(str(audio_path))
    waveform, sample_rate = tensorflow.audio.decode_wav(audio_bytes, desired_channels=1)
    waveform = tensorflow.squeeze(waveform, axis=-1)
    sample_rate_value = int(sample_rate.numpy())
    if sample_rate_value != 16_000:
        raise ValueError(f"Expected 16 kHz audio, got {sample_rate_value}: {audio_path}")
    valid_samples = min(
        int(round(valid_duration_s * 16_000)),
        int(tensorflow.shape(waveform)[0].numpy()),
    )
    if valid_samples <= 0:
        raise ValueError(f"No valid audio samples: {audio_path}")
    offset = max(0, (int(tensorflow.shape(waveform)[0].numpy()) - valid_samples) // 2)
    return waveform[offset : offset + valid_samples]


def expected_shard_ids(
    records: list[dict[str, str]], start: int, end: int
) -> np.ndarray:
    return np.asarray([row["example_id"] for row in records[start:end]], dtype="U20")


def valid_existing_shard(path: Path, expected_ids: np.ndarray) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as shard:
            embeddings = shard["embeddings"]
            mask = shard["mask"]
            return (
                np.array_equal(shard["example_ids"], expected_ids)
                and embeddings.shape[0] == len(expected_ids)
                and mask.shape[:2] == embeddings.shape[:2]
                and embeddings.shape[-1] == 1024
                and np.isfinite(embeddings).all()
                and mask.any(axis=1).all()
            )
    except (OSError, ValueError, KeyError):
        return False


def build_shard(
    *,
    rows: list[dict[str, str]],
    dataset_root: Path,
    yamnet: object,
    tensorflow: object,
) -> tuple[np.ndarray, np.ndarray]:
    extracted: list[np.ndarray] = []
    for row_index, row in enumerate(rows, start=1):
        waveform = load_trimmed_waveform(
            dataset_root / row["audio_path"],
            float(row["view_valid_duration_s"]),
            tensorflow,
        )
        _, embeddings, _ = yamnet(waveform)
        array_float32 = np.asarray(embeddings.numpy(), dtype=np.float32)
        if (
            array_float32.ndim != 2
            or array_float32.shape[1] != 1024
            or not len(array_float32)
        ):
            raise ValueError(
                f"Unexpected YAMNet embedding shape {array_float32.shape} "
                f"for {row['example_id']}"
            )
        if not np.isfinite(array_float32).all():
            raise ValueError(f"YAMNet produced a non-finite embedding for {row['example_id']}")
        if np.max(np.abs(array_float32)) > np.finfo(np.float16).max:
            raise ValueError(f"YAMNet embedding exceeds float16 range for {row['example_id']}")
        array = array_float32.astype(np.float16)
        if not np.isfinite(array).all():
            raise ValueError(f"Float16 cache conversion failed for {row['example_id']}")
        extracted.append(array)
        if row_index % 64 == 0 or row_index == len(rows):
            print(
                f"  Extracted embeddings inside current shard: "
                f"{row_index}/{len(rows)}",
                flush=True,
            )

    max_frames = max(len(item) for item in extracted)
    values = np.zeros((len(extracted), max_frames, 1024), dtype=np.float16)
    mask = np.zeros((len(extracted), max_frames), dtype=np.bool_)
    for index, item in enumerate(extracted):
        values[index, : len(item)] = item
        mask[index, : len(item)] = True
    return values, mask


def precompute(args: argparse.Namespace) -> dict[str, object]:
    try:
        import tensorflow as tf
        import tensorflow_hub as hub
    except ImportError as error:
        raise SystemExit(
            "Install the Colab requirements before extracting embeddings: "
            "pip install -r requirements-colab.txt"
        ) from error

    manifest_path = args.dataset_root / "manifest.csv"
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    print(f"Read {len(records)} manifest rows from {manifest_path}", flush=True)
    args.cache_root.mkdir(parents=True, exist_ok=True)

    metadata = {
        "format_version": 1,
        "yamnet_handle": args.yamnet_handle,
        "manifest_sha256": sha256(manifest_path),
        "manifest_rows": len(records),
        "shard_size": args.shard_size,
        "embedding_dimension": 1024,
        "storage_dtype": "float16",
        "valid_audio_trimmed_before_embedding": True,
    }
    metadata_path = args.cache_root / "cache_metadata.json"
    if metadata_path.is_file():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing != metadata:
            raise ValueError(
                "The existing cache metadata does not match this dataset/config. "
                "Use a new cache directory."
            )
        print(f"Existing cache metadata matches: {metadata_path}", flush=True)
    else:
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"Created cache metadata: {metadata_path}", flush=True)

    print(f"Loading YAMNet from {args.yamnet_handle}", flush=True)
    yamnet = hub.load(args.yamnet_handle)
    shard_paths: list[str] = []
    total_shards = (len(records) + args.shard_size - 1) // args.shard_size
    for shard_index, start in enumerate(range(0, len(records), args.shard_size)):
        end = min(start + args.shard_size, len(records))
        shard_path = args.cache_root / f"embeddings-{shard_index:04d}.npz"
        ids = expected_shard_ids(records, start, end)
        if valid_existing_shard(shard_path, ids):
            print(
                f"Shard {shard_index + 1}/{total_shards} already complete; skipping",
                flush=True,
            )
        else:
            values, mask = build_shard(
                rows=records[start:end],
                dataset_root=args.dataset_root,
                yamnet=yamnet,
                tensorflow=tf,
            )
            temporary = shard_path.with_suffix(".tmp.npz")
            np.savez_compressed(
                temporary,
                example_ids=ids,
                embeddings=values,
                mask=mask,
            )
            temporary.replace(shard_path)
            print(
                f"Saved shard {shard_index + 1}/{total_shards}: "
                f"{len(ids)} examples, {values.shape[1]} frames",
                flush=True,
            )
        shard_paths.append(shard_path.name)

    index = {**metadata, "shards": shard_paths}
    (args.cache_root / "cache_index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"Embedding cache complete: {len(records)} examples in "
        f"{len(shard_paths)} shards at {args.cache_root}",
        flush=True,
    )
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--yamnet-handle", default=DEFAULT_YAMNET_HANDLE)
    args = parser.parse_args()
    if args.shard_size <= 0:
        parser.error("--shard-size must be positive")
    result = precompute(args)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
