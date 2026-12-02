import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@unittest.skipUnless(importlib.util.find_spec("scipy"), "Install the detector training requirements.")
class LocalNegativePathsTest(unittest.TestCase):
    def setUp(self):
        import soundfile as sf

        import prepare_binary_dataset_v2 as dataset

        self.dataset = dataset
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.corpus = self.root / "original"
        audio = self.corpus / "ESC-50" / "audio"
        audio.mkdir(parents=True)
        for i in range(3):
            samples = np.random.default_rng(i).normal(0, 0.1, 48000)
            sf.write(audio / f"{i}.wav", samples, 16000)

    def prepare(self, corpus, recorded_root, output):
        rows = []
        for i in range(3):
            relative = f"audio/{i}.wav"
            rows.append({
                "source_name": "esc50",
                "source_relpath": relative,
                "original_path": str(recorded_root / "ESC-50" / relative),
                "group_id": str(i),
                "split": "train",
                "source_partition": "fold1",
                "domain": "public_clean",
                "mining_score": "",
            })
        manifest = self.root / "manifest.csv"
        with manifest.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        builder = self.dataset.DatasetBuilder(self.root / output)
        with patch.dict(self.dataset.LOCAL_NEGATIVE_CAPS, {"esc50": {"train": 2}}):
            self.dataset.add_local_negatives(builder, manifest, corpus)
        return builder.records

    def test_selection_crops_and_ids_survive_a_corpus_move(self):
        before = self.prepare(self.corpus, self.corpus, "before")
        self.assertEqual(len(before), 2)
        moved = self.corpus.rename(self.root / "moved")
        with patch.object(self.dataset, "DEFAULT_DATASETS_ROOT", moved):
            self.assertEqual(before, self.prepare(None, self.corpus, "old-manifest"))
        self.assertEqual(before, self.prepare(moved, moved, "new-manifest"))

    def test_missing_recording_in_explicit_corpus_reports_its_path(self):
        empty = self.root / "empty"
        with self.assertRaises(FileNotFoundError) as error:
            self.prepare(empty, self.corpus, "output")
        self.assertIn(str(empty / "ESC-50/audio/0.wav"), str(error.exception))
        self.assertFalse((self.root / "output").exists())
