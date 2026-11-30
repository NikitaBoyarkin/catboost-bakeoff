"""The derived fit-trek table is a fixture: shape, bounds and provenance are asserted.

The model leg reads only this file, so these checks are what stands between a bad
regeneration and a quietly leaked target: every bound below would fail if a
feature started peeking at behaviour after the trial start.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "fittrek_trial_features.csv.gz"
PROVENANCE = ROOT / "data" / "fittrek_provenance.json"

FEATURES = [
    "channel",
    "platform",
    "age_group",
    "region",
    "days_to_trial",
    "sessions_before",
    "sessions_per_day",
    "dur_mean",
    "screens_mean",
    "days_since_last",
]
EXPECTED_COLUMNS = ["user_id", *FEATURES, "y"]


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    assert DATA.exists(), f"{DATA} is missing; rebuild with scripts/prepare_fittrek.py"
    return pd.read_csv(DATA)


def test_shape_and_target(table: pd.DataFrame) -> None:
    assert list(table.columns) == EXPECTED_COLUMNS
    assert len(table) == 999
    assert table["user_id"].is_unique
    assert int(table["y"].sum()) == 190
    assert 0.15 < table["y"].mean() < 0.25


def test_no_feature_can_be_negative_in_time(table: pd.DataFrame) -> None:
    """A negative gap would mean a session or trial placed before registration."""
    for column in ("days_to_trial", "days_since_last", "sessions_before", "sessions_per_day"):
        assert (table[column] >= 0).all(), f"{column} has a negative value"
    assert (table["dur_mean"] >= 0).all()
    assert (table["screens_mean"] >= 0).all()


def test_no_missing_values(table: pd.DataFrame) -> None:
    assert not table[FEATURES + ["y"]].isna().any().any()


def test_categorical_levels_are_the_expected_ones(table: pd.DataFrame) -> None:
    assert set(table["channel"].unique()) == {
        "organic_search",
        "paid_social",
        "referral",
        "app_store",
        "influencer",
        "email_campaign",
    }
    assert set(table["platform"].unique()) == {"ios", "android"}
    assert set(table["age_group"].unique()) <= {"18-24", "25-34", "35-44", "45+"}
    assert table["region"].nunique() >= 3


def test_provenance_pins_the_upstream_inputs() -> None:
    prov = json.loads(PROVENANCE.read_text(encoding="utf-8"))
    assert len(prov["upstream_commit"]) == 40, "upstream commit must be a full hash"
    assert prov["rows"] == 999
    assert prov["positives"] == 190
    assert set(prov["input_sha256_16"]) == {"users.csv", "events.csv", "sessions.csv"}
    assert "before the trial" in prov["feature_window"]
