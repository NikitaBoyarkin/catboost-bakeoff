"""Synthetic randomised trial with a heterogeneous treatment effect.

The generator is deliberately explicit: every coefficient below is a choice, not
a fit. That buys two things an observational dataset cannot give:

* the true ATE and the true per-user uplift `tau` are known, so a model's error
  can be separated from noise in the data;
* the sign of the effect is heterogeneous (new users respond, loyal users react
  negatively), which is exactly the situation where a churn-risk ranking and an
  uplift ranking disagree.

Only `y`, `treatment` and the feature columns are used for training. `truth`
(``p0``, ``p1``, ``tau``) is kept for the oracle column in the report and is
never passed to a model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 160_000
TEST_FRACTION = 0.25

#: Cost of one promo contact, RUB. Used only by the money translation.
PROMO_COST_RUB = 10.0

NUMERIC = [
    "tenure_days",
    "orders_90d",
    "sessions_14d",
    "support_tickets",
    "has_app",
]
CATEGORICAL = ["segment", "channel", "device", "city_tier"]
FEATURES = NUMERIC + CATEGORICAL

CHANNELS = ["organic", "referral", "email", "paid_search", "paid_social", "affiliate"]
CHANNEL_P = [0.26, 0.10, 0.17, 0.19, 0.18, 0.10]
SEGMENTS = ["new", "returning", "loyal"]
SEGMENT_P = [0.45, 0.35, 0.20]


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic link, clipped so extreme logits cannot produce 0 or 1 exactly."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@dataclass(frozen=True)
class Rct:
    """Train/test frames plus the test-slice ground truth."""

    train: pd.DataFrame
    test: pd.DataFrame
    truth: pd.DataFrame
    ate: float


def make_rct(n: int = N_ROWS, seed: int = SEED, test_fraction: float = TEST_FRACTION) -> Rct:
    """Generate one RCT and split it by a seeded permutation.

    Treatment is assigned independently of every feature, so the naive
    difference in means is unbiased and any gain from an uplift model is a
    targeting gain, not a de-confounding gain.
    """
    rng = np.random.default_rng(seed)

    segment = rng.choice(SEGMENTS, size=n, p=SEGMENT_P)
    channel = rng.choice(CHANNELS, size=n, p=CHANNEL_P)
    device = rng.choice(["ios", "android", "web"], size=n, p=[0.30, 0.45, 0.25])
    city_tier = rng.choice([1, 2, 3, 4], size=n, p=[0.30, 0.30, 0.25, 0.15]).astype(str)

    has_app = (rng.random(n) < np.where(device == "web", 0.25, 0.85)).astype(int)

    tenure_days = np.where(
        segment == "new",
        rng.integers(1, 46, n),
        np.where(
            segment == "returning",
            rng.integers(46, 241, n),
            rng.integers(241, 1201, n),
        ),
    )

    base_orders = np.where(segment == "loyal", 4.0, np.where(segment == "returning", 1.8, 0.9))
    orders_90d = rng.poisson(
        base_orders * (1.0 + 0.35 * has_app) * (1.0 + 0.15 * (city_tier == "1"))
    )

    base_sessions = np.where(segment == "loyal", 7.0, np.where(segment == "returning", 4.5, 3.0))
    sessions_14d = rng.poisson(base_sessions)

    support_tickets = rng.poisson(0.25, n)

    # Potential order value per conversion. Independent of the effect, so the
    # money translation is a clean multiplication, not a second model.
    order_value = rng.lognormal(mean=4.35 + 0.12 * (city_tier == "1"), sigma=0.45, size=n)

    logit_p0 = (
        -1.55
        + 0.42 * np.log1p(orders_90d)
        + 0.22 * np.log1p(sessions_14d)
        + 0.28 * (segment == "loyal")
        + 0.12 * (segment == "returning")
        + 0.22 * (channel == "referral")
        + 0.10 * (channel == "organic")
        - 0.45 * (channel == "paid_social")
        + 0.25 * has_app
        - 0.18 * support_tickets
        + 0.12 * (city_tier == "1")
    )
    p0 = sigmoid(logit_p0)

    # Additive effect in probability space: easier to read and to turn into money.
    tau = (
        0.020
        + 0.090 * (segment == "new")
        + 0.030 * has_app
        + 0.030 * (channel == "referral")
        - 0.070 * (segment == "loyal")
        - 0.040 * (support_tickets >= 2)
    )
    p1 = np.clip(p0 + tau, 0.001, 0.995)

    treatment = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, np.where(treatment == 1, p1, p0))

    frame = pd.DataFrame(
        {
            "segment": segment,
            "channel": channel,
            "device": device,
            "city_tier": city_tier,
            "has_app": has_app,
            "tenure_days": tenure_days,
            "orders_90d": orders_90d,
            "sessions_14d": sessions_14d,
            "support_tickets": support_tickets,
            "order_value": np.round(order_value, 2),
            "treatment": treatment,
            "y": y,
        }
    )

    perm = rng.permutation(n)
    n_test = int(round(n * test_fraction))
    test_idx, train_idx = perm[:n_test], perm[n_test:]

    truth_cols = ["p0", "p1", "tau", "order_value", "y", "treatment"]
    truth = pd.DataFrame(
        {"p0": p0, "p1": p1, "tau": tau, "order_value": order_value, "y": y, "treatment": treatment}
    )
    truth = truth.iloc[test_idx].reset_index(drop=True)[truth_cols]

    return Rct(
        train=frame.iloc[train_idx].reset_index(drop=True),
        test=frame.iloc[test_idx].reset_index(drop=True),
        truth=truth,
        ate=float(tau.mean()),
    )
