"""Metrics and money for the uplift leg.

`qini_auc_score` and `uplift_at_k` come from scikit-uplift: they are the
reference implementations, and re-implementing them would only add a place to
disagree with the literature. The local code adds three things sklift does not
ship:

* a Qini *curve* for the plot (sklift only returns the area);
* a paired bootstrap, because "Qini 0.41 vs 0.40" means nothing without an
  interval on the difference;
* the money translation, which is the only column a business reader will act on.
"""

from __future__ import annotations

import numpy as np
from sklift.metrics import qini_auc_score, uplift_at_k

from src.dgp import PROMO_COST_RUB


def qini_curve(y_true, uplift, treatment) -> tuple[np.ndarray, np.ndarray]:
    """Return (fraction targeted, incremental conversions per user).

    Standard Qini: sort by predicted uplift, then at each prefix take
    ``conversions_treated - conversions_control * (n_treated / n_control)``.
    The raw curve is in absolute conversions and, with two equal arms, ends at
    half the ATE; multiplying by 2 / n makes the endpoint the ATE and the
    y-axis readable as "extra conversions per user". The 2 assumes a 50/50
    split, which the generator enforces and `tests/test_dgp.py` checks.
    """
    y = np.asarray(y_true, dtype=float)
    t = np.asarray(treatment, dtype=float)
    u = np.asarray(uplift, dtype=float)
    order = np.argsort(-u, kind="stable")
    y, t = y[order], t[order]

    n_t = np.cumsum(t)
    n_c = np.cumsum(1.0 - t)
    conv_t = np.cumsum(y * t)
    conv_c = np.cumsum(y * (1.0 - t))
    qini = conv_t - conv_c * (n_t / np.maximum(n_c, 1.0))

    fraction = np.arange(1, len(y) + 1) / len(y)
    return fraction, qini * 2.0 / len(y)


def targeting_report(
    y_true,
    uplift,
    treatment,
    k: float = 0.1,
    aov: float | None = None,
    cost: float = PROMO_COST_RUB,
    scale: int = 10_000,
) -> dict[str, float]:
    """What happens if the top ``k`` by predicted uplift get the promo.

    ``uplift_at_k`` is measured on the test split (both arms observed), so the
    number is an estimate, not the generator's truth. ``scale`` lifts the
    per-user estimate to a campaign of that many contacts.
    """
    y = np.asarray(y_true, dtype=float)
    t = np.asarray(treatment, dtype=float)
    u = np.asarray(uplift, dtype=float)
    n = len(y)
    m = max(1, int(round(n * k)))
    sel = np.argsort(-u, kind="stable")[:m]

    rate_t = float(y[sel][t[sel] == 1].mean())
    rate_c = float(y[sel][t[sel] == 0].mean())
    lift = rate_t - rate_c

    incremental = lift * scale
    revenue = incremental * (aov if aov is not None else 0.0)
    return {
        "k": k,
        "n_selected": m,
        "rate_treated": rate_t,
        "rate_control": rate_c,
        "uplift": lift,
        "incremental_conversions_per_10k": incremental,
        "incremental_revenue_per_10k": revenue,
        "profit_per_10k": revenue - cost * scale,
    }


def bootstrap_qini(y_true, uplift, treatment, n_boot: int = 200, seed: int = 7) -> dict[str, float]:
    """Percentile bootstrap for the Qini area (independent draws)."""
    y = np.asarray(y_true)
    t = np.asarray(treatment)
    u = np.asarray(uplift)
    rng = np.random.default_rng(seed)
    n = len(y)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        if t[idx].min() == t[idx].max():
            draws[b] = np.nan
            continue
        draws[b] = qini_auc_score(y[idx], u[idx], t[idx])
    draws = draws[~np.isnan(draws)]
    return {
        "mean": float(draws.mean()),
        "lo": float(np.percentile(draws, 2.5)),
        "hi": float(np.percentile(draws, 97.5)),
    }


def bootstrap_qini_diff(
    y_true, uplift_a, uplift_b, treatment, n_boot: int = 200, seed: int = 7
) -> dict[str, float]:
    """Paired bootstrap of ``qini(A) - qini(B)`` on the same resampled rows.

    The pairing is what makes the interval tight enough to answer "is the gap
    real": both models see the same resample, so shared noise cancels.
    """
    y = np.asarray(y_true)
    t = np.asarray(treatment)
    a = np.asarray(uplift_a)
    b = np.asarray(uplift_b)
    rng = np.random.default_rng(seed)
    n = len(y)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        if t[idx].min() == t[idx].max():
            draws[i] = np.nan
            continue
        draws[i] = qini_auc_score(y[idx], a[idx], t[idx]) - qini_auc_score(y[idx], b[idx], t[idx])
    draws = draws[~np.isnan(draws)]
    return {
        "mean": float(draws.mean()),
        "lo": float(np.percentile(draws, 2.5)),
        "hi": float(np.percentile(draws, 97.5)),
        "share_positive": float((draws > 0).mean()),
    }


def decile_table(y_true, uplift, treatment, n_deciles: int = 10) -> list[dict[str, float]]:
    """Per-decile observed uplift, highest predicted uplift first."""
    y = np.asarray(y_true, dtype=float)
    t = np.asarray(treatment, dtype=float)
    u = np.asarray(uplift, dtype=float)
    order = np.argsort(-u, kind="stable")
    rows = []
    for d in range(n_deciles):
        chunk = order[d * len(order) // n_deciles : (d + 1) * len(order) // n_deciles]
        rate_t = float(y[chunk][t[chunk] == 1].mean())
        rate_c = float(y[chunk][t[chunk] == 0].mean())
        rows.append(
            {
                "decile": d + 1,
                "n": int(len(chunk)),
                "rate_treated": rate_t,
                "rate_control": rate_c,
                "uplift": rate_t - rate_c,
            }
        )
    return rows


__all__ = [
    "bootstrap_qini",
    "bootstrap_qini_diff",
    "decile_table",
    "qini_curve",
    "targeting_report",
    "uplift_at_k",
    "qini_auc_score",
]
