import tempfile
import unittest
from pathlib import Path

import pandas as pd

from esp32_trigger.data import _shuffle_training_rows, load_manifest


class ManifestPathTest(unittest.TestCase):
    def test_relative_audio_paths_are_resolved_from_dataset_root(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_root = Path(temporary_directory)
            manifest_dir = dataset_root / "manifests"
            manifest_dir.mkdir()
            manifest_path = manifest_dir / "manifest.csv"
            manifest_path.write_text(
                "filepath,label,split,sample_weight\n"
                "train/cry/example.wav,cry,train,2.5\n",
                encoding="utf-8",
            )

            manifest = load_manifest(manifest_path)

            self.assertEqual(
                manifest.iloc[0]["filepath"],
                str((dataset_root / "train/cry/example.wav").resolve()),
            )
            self.assertEqual(float(manifest.iloc[0]["sample_weight"]), 2.5)

    def test_training_rows_are_globally_mixed_and_deterministic(self):
        ordered = pd.DataFrame(
            {
                "filepath": [f"cry-{index}" for index in range(100)]
                + [f"non-cry-{index}" for index in range(100)],
                "label_id": [1] * 100 + [0] * 100,
                "source_name": ["positive_source"] * 100
                + ["negative_source"] * 100,
            }
        )

        first = _shuffle_training_rows(ordered, seed=42)
        second = _shuffle_training_rows(ordered, seed=42)

        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(set(first.iloc[:32]["label_id"]), {0, 1})
        self.assertEqual(
            set(first.iloc[:32]["source_name"]),
            {"positive_source", "negative_source"},
        )
        self.assertNotEqual(first["label_id"].tolist(), ordered["label_id"].tolist())


if __name__ == "__main__":
    unittest.main()
