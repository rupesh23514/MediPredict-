"""Basic tests for preprocessing helpers."""

import pandas as pd

from ml.preprocessing import align_features


def test_align_features_fills_missing_columns():
    frame = pd.DataFrame({"a": [1], "b": [2]})
    aligned = align_features(frame, ["a", "b", "c"], fill_value=0)
    assert list(aligned.columns) == ["a", "b", "c"]
    assert aligned["c"].iloc[0] == 0
