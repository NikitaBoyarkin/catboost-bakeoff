"""The generator is a fixture: its properties are assertions, not comments."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.dgp import FEATURES, make_rct


def test_ate_is_positive_but_modest() -> None:
    data = make_rct(seed=42)
    assert 0.03 < data.ate < 0.12, f"true ATE {data.ate} outside the designed range"


def test_effect_is_heterogeneous_with_sleeping_dogs() -> None:
    truth = make_rct(seed=42).truth
    assert truth["tau"].std() > 0.03, "no heterogeneity: an uplift model has nothing to learn"
    assert (truth["tau"] < 0).mean() > 0.05, "no negative-effect segment"


def test_treatment_assignment_is_balanced_and_independent() -> None:
    train = make_rct(seed=42).train
    assert 0.48 < train["treatment"].mean() < 0.52
    by_segment = train.groupby("segment", observed=True)["treatment"].mean()
    assert (by_segment - 0.5).abs().max() < 0.02, f"treatment leaked into a segment: {by_segment}"


def test_frames_are_clean_and_disjoint() -> None:
    data = make_rct(seed=42)
    for frame in (data.train, data.test):
        assert set(FEATURES) <= set(frame.columns)
        assert not frame[FEATURES].isna().any().any()
        assert len(frame) > 0
    assert len(data.train) + len(data.test) == 160_000


def test_observed_ate_tracks_the_truth() -> None:
    data = make_rct(seed=42)
    test = data.test
    observed = (
        test.loc[test["treatment"] == 1, "y"].mean() - test.loc[test["treatment"] == 0, "y"].mean()
    )
    assert abs(observed - data.ate) < 0.02, (
        f"observed {observed:.4f} vs true {data.ate:.4f}: the RCT is not balanced"
    )


def test_generator_is_reproducible() -> None:
    a = make_rct(seed=7)
    b = make_rct(seed=7)
    pd.testing.assert_frame_equal(a.train, b.train)
    pd.testing.assert_frame_equal(a.test, b.test)
    assert np.isclose(a.ate, b.ate)
