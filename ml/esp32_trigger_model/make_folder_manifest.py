import argparse
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser("Build a dataset manifest from train/val/test class folders")
    parser.add_argument("--dataset-root", required=True, help="Root directory containing split/class WAV folders.")
    parser.add_argument("--output", default="./data/manifest.csv", help="Output manifest CSV path.")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    rows = []

    for split in ("train", "val", "test"):
        for label in ("cry", "non_cry"):
            folder = dataset_root / split / label
            if not folder.exists():
                continue
            for wav_path in sorted(folder.rglob("*.wav")):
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
