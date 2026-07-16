import unittest
from pathlib import Path

from build_fixed_dataset import (
    allocate_group_splits,
    donate_family_id,
    donate_subject_id,
    esc_split,
    interval_overlap,
    merge_intervals,
    outside_guard,
    urban_split,
    window_starts,
)


class FixedDatasetBuilderTest(unittest.TestCase):
    def test_donate_original_and_rerecord_share_subject_and_family(self):
        original = Path(
            "hungry/02ead89b-aa02-453e-8b83-6ebde9fe7551-1430233132879-1.7-m-26-hu.wav"
        )
        rerecorded = Path(
            "hungry/02ead89b-aa02-453e-8b83-6ebde9fe7551-1430233132879-1.7-m-26-hu_rerecorded.wav"
        )

        self.assertEqual(donate_subject_id(original), donate_subject_id(rerecorded))
        self.assertEqual(donate_family_id(original), donate_family_id(rerecorded))

    def test_group_split_assignment_is_deterministic_and_exclusive(self):
        groups = [f"group-{index}" for index in range(100)]
        first = allocate_group_splits(groups, seed=7)
        second = allocate_group_splits(list(reversed(groups)), seed=7)

        self.assertEqual(first, second)
        self.assertEqual(set(first), set(groups))
        self.assertEqual(sum(split == "train" for split in first.values()), 70)
        self.assertEqual(sum(split == "val" for split in first.values()), 15)
        self.assertEqual(sum(split == "test" for split in first.values()), 15)

    def test_native_fold_splits_are_preserved(self):
        self.assertEqual([esc_split(fold) for fold in range(1, 6)], [
            "train", "train", "train", "val", "test"
        ])
        self.assertEqual(urban_split(8), "train")
        self.assertEqual(urban_split(9), "val")
        self.assertEqual(urban_split(10), "test")

    def test_annotation_overlap_and_guard(self):
        intervals = merge_intervals([(0.4, 0.8), (0.7, 1.1), (2.0, 2.5)])

        self.assertEqual(intervals, [(0.4, 1.1), (2.0, 2.5)])
        self.assertAlmostEqual(interval_overlap(0.0, 1.0, intervals), 0.6)
        self.assertFalse(outside_guard(1.2, 1.4, intervals))
        self.assertTrue(outside_guard(1.31, 1.7, intervals))

    def test_windowing_includes_end_alignment(self):
        starts = window_starts(35_200, hop_samples=8_000)

        self.assertEqual(starts, [0, 8_000, 16_000, 19_200])


if __name__ == "__main__":
    unittest.main()
