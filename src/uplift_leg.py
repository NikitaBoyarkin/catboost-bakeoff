"""Uplift leg: same RCT, three learners, one money column.

Two of the learners are CatBoost (S-learner, T-learner) and one is LightGBM
(T-learner) with native categorical support, so the comparison separates two
questions that are usually conflated:

* CatBoost vs LightGBM, both with native categorical handling;
* S-learner vs T-learner on the same CatBoost base model.

The oracle row (`tau` from the generator) is the ceiling: it says how much
targeting gain exists in this data at all, so a small model gap can be read
against the total headroom instead of against zero.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklift.metrics import uplift_auc_score
from sklift.models import SoloModel, TwoModels

from src.dgp import CATEGORICAL, FEATURES, PROMO_COST_RUB, Rct, make_rct
from src.metrics import (
    bootstrap_qini,
    bootstrap_qini_diff,
    decile_table,
    qini_auc_score,
    qini_curve,
    targeting_report,
    uplift_at_k,
)

SEED = 42
THREADS = 4
CATEGORY_LEVELS = {
    "segment": ["new", "returning", "loyal"],
    "channel": ["organic", "referral", "email", "paid_search", "paid_social", "affiliate"],
    "device": ["ios", "android", "web"],
    "city_tier": ["1", "2", "3", "4"],
}


def catboost_estimator() -> CatBoostClassifier:
    """CatBoost with the categorical columns declared by name.

    `one_hot_max_size` is left at its default so CTRs do the work; declaring
    `cat_features` is the whole point of the leg.
    """
    return CatBoostClassifier(
        iterations=400,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3.0,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=SEED,
        thread_count=THREADS,
        verbose=False,
        allow_writing_files=False,
        cat_features=CATEGORICAL,
    )


def lightgbm_estimator() -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=40,
        random_state=SEED,
        deterministic=True,
        force_row_wise=True,
        n_jobs=THREADS,
        verbose=-1,
    )


def _lgbm_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Category dtype with fixed levels, so train and test share a mapping."""
    out = df[FEATURES].copy()
    for col, levels in CATEGORY_LEVELS.items():
        out[col] = pd.Categorical(out[col], categories=levels)
    return out


def _score(y, uplift, treatment, truth, aov: float) -> dict:
    return {
        "qini": float(qini_auc_score(y, uplift, treatment)),
        "uplift_auc": float(uplift_auc_score(y, uplift, treatment)),
        "uplift_at_10": float(uplift_at_k(y, uplift, treatment, strategy="overall", k=0.1)),
        "uplift_at_20": float(uplift_at_k(y, uplift, treatment, strategy="overall", k=0.2)),
        "corr_with_truth": float(np.corrcoef(uplift, truth["tau"])[0, 1]),
        "targeting": targeting_report(y, uplift, treatment, k=0.1, aov=aov, cost=PROMO_COST_RUB),
    }


def run_uplift_leg(data: Rct | None = None, plot: bool = True) -> dict:
    data = data or make_rct()
    train, test = data.train, data.test

    X_train, y_train, t_train = train[FEATURES], train["y"], train["treatment"]
    X_test, y_test, t_test = test[FEATURES], test["y"], test["treatment"]

    aov = float(test.loc[test["y"] == 1, "order_value"].mean())
    observed_ate = float(y_test[t_test == 1].mean() - y_test[t_test == 0].mean())

    models: dict[str, object] = {}
    timings: dict[str, float] = {}

    started = time.perf_counter()
    models["catboost_t"] = TwoModels(
        estimator_trmnt=catboost_estimator(),
        estimator_ctrl=catboost_estimator(),
        method="vanilla",
    ).fit(X_train, y_train, t_train)
    timings["catboost_t"] = time.perf_counter() - started

    started = time.perf_counter()
    models["catboost_s"] = SoloModel(estimator=catboost_estimator(), method="dummy").fit(
        X_train, y_train, t_train
    )
    timings["catboost_s"] = time.perf_counter() - started

    started = time.perf_counter()
    models["lightgbm_t"] = TwoModels(
        estimator_trmnt=lightgbm_estimator(),
        estimator_ctrl=lightgbm_estimator(),
        method="vanilla",
    ).fit(_lgbm_frame(train), y_train, t_train)
    timings["lightgbm_t"] = time.perf_counter() - started

    scores: dict[str, dict] = {}
    for name, model in models.items():
        X = _lgbm_frame(test) if name.startswith("lightgbm") else X_test
        uplift = np.asarray(model.predict(X))
        scores[name] = _score(y_test.to_numpy(), uplift, t_test.to_numpy(), data.truth, aov)
        scores[name]["qini_ci"] = bootstrap_qini(y_test, uplift, t_test)
        models[name] = uplift  # keep predictions, drop the fitted object

    oracle_uplift = data.truth["tau"].to_numpy()
    oracle = _score(y_test.to_numpy(), oracle_uplift, t_test.to_numpy(), data.truth, aov)

    diff = bootstrap_qini_diff(y_test, models["catboost_t"], models["lightgbm_t"], t_test)
    diff_s_t = bootstrap_qini_diff(y_test, models["catboost_s"], models["catboost_t"], t_test)

    blank = targeting_report(y_test, np.full(len(y_test), 0.5), t_test, k=1.0, aov=aov)

    deciles = {name: decile_table(y_test, uplift, t_test) for name, uplift in models.items()}

    if plot:
        _plot_qini(data.truth, models, oracle_uplift)
        _write_deciles(deciles)

    return {
        "n": {"train": int(len(train)), "test": int(len(test))},
        "ate_true": data.ate,
        "ate_observed": observed_ate,
        "aov": aov,
        "promo_cost_rub": PROMO_COST_RUB,
        "models": scores,
        "oracle": oracle,
        "qini_diff_catboost_t_minus_lightgbm_t": diff,
        "qini_diff_catboost_s_minus_catboost_t": diff_s_t,
        "blanket": blank,
        "fit_seconds": timings,
        "deciles": deciles,
    }


def _plot_qini(truth: pd.DataFrame, predictions: dict[str, np.ndarray], oracle: np.ndarray) -> None:
    out = Path("docs/figures")
    out.mkdir(parents=True, exist_ok=True)

    y, t = truth["y"].to_numpy(), truth["treatment"].to_numpy()
    fig, ax = plt.subplots(figsize=(8.4, 4.8), facecolor="white")
    ax.set_facecolor("white")

    palette = {"catboost_t": "#2a6f97", "catboost_s": "#c1121f", "lightgbm_t": "#e09f3e"}
    labels = {
        "catboost_t": "CatBoost, T-learner",
        "catboost_s": "CatBoost, S-learner",
        "lightgbm_t": "LightGBM, T-learner",
    }
    for name, uplift in predictions.items():
        frac, curve = qini_curve(y, uplift, t)
        ax.plot(frac, curve, color=palette[name], lw=2.0, label=labels[name])

    frac, curve = qini_curve(y, oracle, t)
    ax.plot(frac, curve, color="#6c757d", lw=1.6, ls="--", label="oracle (true tau)")

    ax.axhline(0, color="#adb5bd", lw=1)
    ax.axvline(0.1, color="#adb5bd", lw=1, ls=":")
    ax.set_xlim(0, 1)
    ax.set_xlabel("доля клиентов, получивших промо (сортировка по предсказанию)")
    ax.set_ylabel("доп. конверсий на клиента")
    ax.set_title("Qini: кого позвать, чтобы промо сработало", loc="left", color="#1b1f24")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "uplift_qini.png", dpi=160, facecolor="white")
    plt.close(fig)


def _write_deciles(deciles: dict[str, list[dict]]) -> None:
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    rows = []
    for name, table in deciles.items():
        for row in table:
            rows.append({"model": name, **row})
    pd.DataFrame(rows).to_csv(out / "uplift_deciles.csv", index=False)
