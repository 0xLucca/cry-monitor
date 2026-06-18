import argparse
import hashlib
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(
        "Build a dataset manifest from flat cry/non_cry folders with deterministic splits"
    )
    parser.add_argument(
        "--dataset-root",
        required=True,
        help="Root directory containing cry/ and non_cry/ WAV folders.",
    )
    parser.add_argument(
        "--output",
        default="./data/manifest.csv",
        help="Output manifest CSV path.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Train split ratio.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Validation split ratio.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Test split ratio.",
    )
    return parser.parse_args()


def hashed_split(key, train_ratio, val_ratio, test_ratio):
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    value = int(digest[:8], 16) / 0xFFFFFFFF
    if value < train_ratio:
        return "train"
    if value < train_ratio + val_ratio:
        return "val"
    return "test"


def infer_split_from_path(path):
    split_aliases = {
        "train": {"train", "training"},
        "val": {"val", "valid", "validate", "validation"},
        "test": {"test", "testing"},
    }
    for part in [p.lower() for p in path.parts]:
        for split, aliases in split_aliases.items():
            if part in aliases:
                return split
    return None


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    rows = []

    for label in ("cry", "non_cry"):
        folder = dataset_root / label
        if not folder.exists():
            continue

        for wav_path in sorted(folder.rglob("*.wav")):
            split = infer_split_from_path(wav_path)
            if split is None:
                split = hashed_split(
                    wav_path.as_posix().lower(),
                    train_ratio=args.train_ratio,
                    val_ratio=args.val_ratio,
                    test_ratio=args.test_ratio,
                )
            rows.append(
                {
                    "filepath": str(wav_path.resolve()),
                    "label": label,
                    "split": split,
                }
            )

    if not rows:
        raise ValueError(f"No WAV files found under {dataset_root}")

    manifest = pd.DataFrame(rows)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_path, index=False)
    print(output_path.resolve())
    print(manifest.groupby(["split", "label"]).size())


if __name__ == "__main__":
    main()
