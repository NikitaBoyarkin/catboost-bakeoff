"""Money and Qini arithmetic, checked against properties rather than snapshots."""

from __future__ import annotations

import numpy as np

from src.dgp import PROMO_COST_RUB, make_rct
from src.metrics import (
    bootstrap_qini,
    bootstrap_qini_diff,
    decile_table,
    qini_auc_score,
    qini_curve,
    targeting_report,
)


def _oracle_case(seed: int = 3):
    data = make_rct(seed=seed)
    test = data.test
    return (
        test["y"].to_numpy(),
        test["treatment"].to_numpy(),
        data.truth["tau"].to_numpy(),
        test,
    )


def test_perfect_uplift_beats_a_constant_score() -> None:
    y, t, tau, _ = _oracle_case()
    oracle = qini_auc_score(y, tau, t)
    flat = qini_auc_score(y, np.full_like(tau, tau.mean()), t)
    assert oracle > 0.02, f"oracle Qini {oracle} is not positive"
    assert abs(flat) < 0.01, f"a constant score should have no targeting value, got {flat}"


def test_qini_curve_starts_at_zero_and_has_matching_length() -> None:
    y, t, tau, _ = _oracle_case()
    fraction, curve = qini_curve(y, tau, t)
    assert len(fraction) == len(curve) == len(y)
    assert fraction[0] > 0 and fraction[-1] == 1.0
    assert np.all(np.diff(fraction) > 0)


def test_targeting_report_arithmetic_is_internally_consistent() -> None:
    y, t, tau, test = _oracle_case()
    aov = float(test.loc[test["y"] == 1, "order_value"].mean())
    report = targeting_report(y, tau, t, k=0.1, aov=aov, cost=PROMO_COST_RUB, scale=10_000)
    assert report["n_selected"] == 4_000
    assert 0 <= report["rate_control"] < report["rate_treated"] <= 1
    assert report["uplift"] == report["rate_treated"] - report["rate_control"]
    assert report["incremental_conversions_per_10k"] == report["uplift"] * 10_000
    assert report["incremental_revenue_per_10k"] == report["incremental_conversions_per_10k"] * aov
    assert (
        report["profit_per_10k"] == report["incremental_revenue_per_10k"] - PROMO_COST_RUB * 10_000
    )


def test_bootstrap_interval_brackets_its_own_mean() -> None:
    y, t, tau, _ = _oracle_case()
    ci = bootstrap_qini(y, tau, t, n_boot=40, seed=11)
    assert ci["lo"] <= ci["mean"] <= ci["hi"]
    assert ci["hi"] - ci["lo"] > 0


def test_paired_bootstrap_is_centred_on_the_observed_gap() -> None:
    y, t, tau, _ = _oracle_case()
    rng = np.random.default_rng(0)
    noisy = tau + rng.normal(0, 0.02, len(tau))
    diff = bootstrap_qini_diff(y, tau, noisy, t, n_boot=40, seed=11)
    observed = qini_auc_score(y, tau, t) - qini_auc_score(y, noisy, t)
    assert abs(diff["mean"] - observed) < 0.005
    assert 0 <= diff["share_positive"] <= 1


def test_deciles_cover_the_population_exactly_once() -> None:
    y, t, tau, _ = _oracle_case()
    table = decile_table(y, tau, t)
    assert len(table) == 10
    assert sum(row["n"] for row in table) == len(y)
    assert table[0]["uplift"] > table[-1]["uplift"], "oracle deciles must be monotone"
