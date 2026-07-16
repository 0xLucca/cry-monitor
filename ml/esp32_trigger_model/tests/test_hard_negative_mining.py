import pandas as pd

from mine_hard_negatives import select_hard_negatives


def test_select_hard_negatives_excludes_existing_and_enforces_separation():
    windows = pd.DataFrame(
        {
            "recording_id": ["a"] * 5,
            "original_path": ["a.wav"] * 5,
            "source_name": ["noise"] * 5,
            "window_start_s": [0.0, 0.25, 0.5, 1.0, 1.5],
            "window_rms": [0.01] * 5,
            "int8_score": [0.99, 0.98, 0.97, 0.96, 0.40],
        }
    )
    manifest = pd.DataFrame(
        {
            "split": ["train"],
            "label": ["non_cry"],
            "original_path": ["a.wav"],
            "window_start_s": [0.0],
        }
    )
    selected = select_hard_negatives(
        windows,
        manifest,
        minimum_score=0.5,
        minimum_rms=0.0002,
        maximum_per_recording=3,
        minimum_separation_s=0.5,
    )
    assert selected["window_start_s"].tolist() == [0.25, 1.0]
