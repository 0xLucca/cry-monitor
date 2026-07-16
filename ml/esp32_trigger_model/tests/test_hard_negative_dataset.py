import numpy as np
import pandas as pd

from build_hard_negative_dataset import assign_balanced_hard_negative_weights


def test_hard_negative_weights_preserve_source_mass_and_double_row_emphasis():
    manifest = pd.DataFrame(
        {
            "split": ["train"] * 6,
            "label": ["cry", "cry", "non_cry", "non_cry", "non_cry", "non_cry"],
            "source_name": ["cry_a", "cry_a", "noise_a", "noise_a", "noise_b", "noise_b"],
            "hard_negative": [False, False, False, True, False, False],
        }
    )
    weighted = assign_balanced_hard_negative_weights(manifest, 2.0)
    source_mass = weighted.groupby(["label", "source_name"])["sample_weight"].sum()
    assert np.isclose(source_mass["non_cry", "noise_a"], source_mass["non_cry", "noise_b"])
    noise_a = weighted[weighted["source_name"].eq("noise_a")]
    hard = noise_a.loc[noise_a["hard_negative"], "sample_weight"].iloc[0]
    regular = noise_a.loc[~noise_a["hard_negative"], "sample_weight"].iloc[0]
    assert np.isclose(hard, regular * 2.0)
