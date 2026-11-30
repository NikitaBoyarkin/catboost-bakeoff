"""Synthetic churn cohort with categorical drivers.

The logit below is monotone in the two features a retention team argues about
(`days_since_last_order` raises churn, `orders_30d` lowers it), which lets the
churn leg test something an observational dataset cannot: does a monotone
constraint cost quality, and how much?

No leakage is built in: every feature is knowable at scoring time, and the
target is a single horizon flag, not a future aggregate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 60_000
TEST_FRACTION = 0.25

NUMERIC = [
    "tenure_days",
    "days_since_last_order",
    "orders_30d",
    "sessions_14d",
    "support_tickets_90d",
    "failed_payments",
    "discount_share",
    "avg_check",
]
CATEGORICAL = ["plan", "channel", "device", "payment_method", "city", "campaign"]
FEATURES = NUMERIC + CATEGORICAL

PLANS = ["basic", "standard", "premium"]
CHANNELS = ["organic", "referral", "email", "paid_search", "paid_social"]
DEVICES = ["ios", "android", "web"]
PAYMENTS = ["card", "wallet", "bnpl", "bank_transfer"]

#: Real product data carries high-cardinality ids. 300 cities and 120 campaigns
#: are the point of the leg: a model that ignores the type must order the codes.
N_CITIES = 300
N_CAMPAIGNS = 120


@dataclass(frozen=True)
class ChurnData:
    train: pd.DataFrame
    test: pd.DataFrame


def _z(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return (values - values.mean()) / values.std()


def make_churn(
    n: int = N_ROWS, seed: int = SEED, test_fraction: float = TEST_FRACTION
) -> ChurnData:
    rng = np.random.default_rng(seed)

    tenure_days = rng.integers(1, 901, n)
    days_since_last_order = np.minimum(rng.exponential(scale=25.0, size=n), 120).astype(int)
    orders_30d = rng.poisson(1.2, n)
    sessions_14d = rng.poisson(3.0, n)
    support_tickets_90d = rng.poisson(0.4, n)
    failed_payments = np.minimum(rng.poisson(0.2, n), 3)
    discount_share = rng.beta(2.0, 5.0, n)
    avg_check = rng.lognormal(mean=4.6, sigma=0.4, size=n)

    plan = rng.choice(PLANS, n, p=[0.50, 0.35, 0.15])
    channel = rng.choice(CHANNELS, n, p=[0.30, 0.10, 0.15, 0.27, 0.18])
    device = rng.choice(DEVICES, n, p=[0.30, 0.45, 0.25])
    payment_method = rng.choice(PAYMENTS, n, p=[0.55, 0.25, 0.10, 0.10])

    city_ranks = np.arange(1, N_CITIES + 1)
    city_p = 1.0 / city_ranks
    city_p = city_p / city_p.sum()
    city_index = rng.choice(N_CITIES, n, p=city_p)
    city = np.array([f"city_{i:03d}" for i in city_index])

    campaign_index = rng.integers(0, N_CAMPAIGNS, n)
    campaign = np.array([f"campaign_{i:03d}" for i in campaign_index])

    # Unobserved-in-features city/campaign intercepts: the signal that only a
    # high-cardinality-aware model can use, and that integer codes destroy.
    city_effect = rng.normal(0.0, 0.35, N_CITIES)
    campaign_effect = rng.normal(0.0, 0.25, N_CAMPAIGNS)

    logit = (
        -1.05
        + 1.15 * _z(days_since_last_order)
        - 0.85 * _z(orders_30d)
        - 0.55 * _z(sessions_14d)
        + 0.45 * _z(failed_payments)
        + 0.30 * _z(support_tickets_90d)
        - 0.45 * _z(tenure_days)
        + 0.35 * (plan == "basic")
        - 0.20 * (plan == "premium")
        + 0.30 * (channel == "paid_social")
        - 0.15 * (channel == "referral")
        + 0.20 * (payment_method == "bnpl")
        + 0.12 * (device == "web")
        + city_effect[city_index]
        + campaign_effect[campaign_index]
    )
    churn = rng.binomial(1, 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30))))

    frame = pd.DataFrame(
        {
            "tenure_days": tenure_days,
            "days_since_last_order": days_since_last_order,
            "orders_30d": orders_30d,
            "sessions_14d": sessions_14d,
            "support_tickets_90d": support_tickets_90d,
            "failed_payments": failed_payments,
            "discount_share": np.round(discount_share, 4),
            "avg_check": np.round(avg_check, 2),
            "plan": plan,
            "channel": channel,
            "device": device,
            "payment_method": payment_method,
            "city": city,
            "campaign": campaign,
            "churn": churn,
        }
    )

    perm = rng.permutation(n)
    n_test = int(round(n * test_fraction))
    test_idx, train_idx = perm[:n_test], perm[n_test:]
    return ChurnData(
        train=frame.iloc[train_idx].reset_index(drop=True),
        test=frame.iloc[test_idx].reset_index(drop=True),
    )
