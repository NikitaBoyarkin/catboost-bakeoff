"""Derive the trial-to-paid table from the fit-trek project.

The upstream dataset (users/events/sessions, ~5.6 MB) lives in another project,
so the model leg does not read it at runtime. This script is the documented,
one-off transformation that produced the committed
`data/fittrek_trial_features.csv`, and it records upstream provenance in
`data/fittrek_provenance.json`.

Feature window: everything strictly before the trial start. The target
(subscription) happens 6-17 days after registration, while all features are
measured at the trial timestamp, so no feature sees the outcome.

Usage:
    uv run python scripts/prepare_fittrek.py [--base PATH]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_BASE = Path.home() / "Desktop/00 ide/00 portfolio/00 portfolio - claude/fit-trek"
DATA = Path("data/fittrek_trial_features.csv.gz")
PROVENANCE = Path("data/fittrek_provenance.json")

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
CATEGORICAL = ["channel", "platform", "age_group", "region"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def _upstream_commit(base: Path) -> tuple[str, bool]:
    """Last commit touching the path, else the repo HEAD; plus a tracked flag."""
    try:
        touched = subprocess.run(
            ["git", "-C", str(base), "log", "-1", "--format=%H", "--", "."],
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()
        if touched:
            return touched, True
        head = subprocess.run(
            ["git", "-C", str(base), "rev-parse", "HEAD"],
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()
        return head or "unknown", False
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "not-a-git-repo", False


def build(base: Path) -> tuple[pd.DataFrame, dict]:
    users = pd.read_csv(base / "users.csv", parse_dates=["registration_date"])
    events = pd.read_csv(base / "events.csv", parse_dates=["event_timestamp"])
    sessions = pd.read_csv(base / "sessions.csv", parse_dates=["session_date"])

    trial = (
        events.loc[events["event_name"] == "trial_start", ["user_id", "event_timestamp"]]
        .rename(columns={"event_timestamp": "trial_ts"})
        .drop_duplicates("user_id")
    )
    frame = users.merge(trial, on="user_id", how="inner")
    frame["trial_date"] = frame["trial_ts"].dt.normalize()
    frame["days_to_trial"] = (
        frame["trial_ts"] - frame["registration_date"]
    ).dt.total_seconds() / 86_400.0

    # Sessions strictly before the trial day: the session logged on the trial
    # day itself may already reflect the trial funnel, so it is excluded.
    pre = sessions.merge(frame[["user_id", "registration_date", "trial_date"]], on="user_id")
    pre = pre[
        (pre["session_date"] >= pre["registration_date"])
        & (pre["session_date"] < pre["trial_date"])
    ]
    agg = pre.groupby("user_id").agg(
        sessions_before=("session_duration_sec", "size"),
        dur_sum=("session_duration_sec", "sum"),
        dur_mean=("session_duration_sec", "mean"),
        screens_mean=("screens_viewed", "mean"),
        last_session=("session_date", "max"),
    )
    frame = frame.merge(agg, left_on="user_id", right_index=True, how="left")

    frame["sessions_before"] = frame["sessions_before"].fillna(0).astype(int)
    frame["dur_mean"] = frame["dur_mean"].fillna(0.0)
    frame["screens_mean"] = frame["screens_mean"].fillna(0.0)
    frame["active_days"] = np.maximum(frame["days_to_trial"], 1.0)
    frame["sessions_per_day"] = frame["sessions_before"] / frame["active_days"]
    frame["days_since_last"] = (frame["trial_date"] - frame["last_session"]).dt.days
    frame["days_since_last"] = frame["days_since_last"].fillna(frame["days_to_trial"]).clip(lower=0)

    subscribed = set(events.loc[events["event_name"] == "subscription", "user_id"])
    frame["y"] = frame["user_id"].isin(subscribed).astype(int)

    # Guards for the leakage claim: nothing may predate the trial negatively or
    # be measured after the trial timestamp.
    assert (frame["days_since_last"] >= 0).all()
    assert (frame["days_to_trial"] >= 0).all()
    assert (frame["sessions_before"] >= 0).all()

    out = frame[["user_id", *FEATURES, "y"]].copy()
    assert not out[FEATURES + ["y"]].isna().any().any(), "derived table carries missing values"

    commit, tracked = _upstream_commit(base)
    meta = {
        "source": "fit-trek (portfolio project)",
        "upstream_path": str(base).replace(str(Path.home()), "~"),
        "upstream_commit": commit,
        "upstream_path_tracked": tracked,
        "input_sha256_16": {
            name: _sha256(base / name) for name in ("users.csv", "events.csv", "sessions.csv")
        },
        "built_on": date.today().isoformat(),
        "feature_window": "strictly before the trial start; sessions on the trial day excluded",
        "rows": int(len(out)),
        "positives": int(out["y"].sum()),
        "positive_rate": round(float(out["y"].mean()), 4),
        "features": FEATURES,
        "categorical": CATEGORICAL,
    }
    return out, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Rebuild the fit-trek trial-to-paid table.")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    args = ap.parse_args()

    out, meta = build(args.base)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 keeps the blob byte-identical across rebuilds, so a regeneration
    # that changes nothing produces no diff.
    DATA.write_bytes(gzip.compress(out.to_csv(index=False).encode("utf-8"), 9, mtime=0))
    PROVENANCE.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[wrote {DATA}: {len(out)} rows, {meta['positives']} positives]")
    print(f"[wrote {PROVENANCE}: upstream {meta['upstream_commit'][:12]}]")


if __name__ == "__main__":
    main()
