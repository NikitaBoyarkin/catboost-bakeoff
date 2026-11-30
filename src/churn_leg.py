"""Churn leg: CatBoost with declared categoricals, with and without monotone rules.

Four variants, because the interesting question is not "is CatBoost good" but
"what do you pay for each thing you ask of it":

* `catboost_native` — categoricals declared, no constraints: the quality ceiling;
* `catboost_monotone` — the same model plus business monotonicity: the one you
  can defend in a retention review;
* `catboost_numeric` — categoricals passed as integer codes without
  `cat_features`: the documented mistake, measured;
* `lightgbm_native` — LightGBM with `category` dtype: the fair rival.

SHAP is computed with CatBoost's own `ShapValues`, not `shap.TreeExplainer`, so
the explanation comes from the model that is actually shipped and does not
depend on a third-party parser of the model format.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.churn_dgp import (
    CATEGORICAL,
    FEATURES,
    N_CAMPAIGNS,
    N_CITIES,
    NUMERIC,
    ChurnData,
    make_churn,
)

SEED = 42
THREADS = 4
TOP_DECILE = 0.1
SHAP_SAMPLE = 4_000

MONOTONE = {
    "days_since_last_order": 1,
    "orders_30d": -1,
    "sessions_14d": -1,
    "failed_payments": 1,
    "support_tickets_90d": 1,
    "tenure_days": -1,
}
CONSTRAINTS = [MONOTONE.get(name, 0) for name in FEATURES]

CITY_LEVELS = [f"city_{i:03d}" for i in range(N_CITIES)]
CAMPAIGN_LEVELS = [f"campaign_{i:03d}" for i in range(N_CAMPAIGNS)]
CATEGORY_LEVELS = {
    "plan": ["basic", "standard", "premium"],
    "channel": ["organic", "referral", "email", "paid_search", "paid_social"],
    "device": ["ios", "android", "web"],
    "payment_method": ["card", "wallet", "bnpl", "bank_transfer"],
    "city": CITY_LEVELS,
    "campaign": CAMPAIGN_LEVELS,
}


def catboost_estimator(native: bool, monotone: bool = False) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3.0,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=SEED,
        thread_count=THREADS,
        verbose=False,
        allow_writing_files=False,
        cat_features=CATEGORICAL if native else None,
        monotone_constraints=CONSTRAINTS if monotone else None,
    )


def lightgbm_estimator() -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=40,
        random_state=SEED,
        deterministic=True,
        force_row_wise=True,
        n_jobs=THREADS,
        verbose=-1,
    )


def _coded(df: pd.DataFrame) -> pd.DataFrame:
    """Integer codes for categoricals, fixed levels so train/test agree."""
    out = df[FEATURES].copy()
    for col, levels in CATEGORY_LEVELS.items():
        out[col] = pd.Categorical(out[col], categories=levels).codes
    return out


def _lgbm_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df[FEATURES].copy()
    for col, levels in CATEGORY_LEVELS.items():
        out[col] = pd.Categorical(out[col], categories=levels)
    return out


def _metrics(y: np.ndarray, p: np.ndarray, k: float = TOP_DECILE) -> dict[str, float]:
    m = max(1, int(round(len(y) * k)))
    sel = np.argsort(-p, kind="stable")[:m]
    base_rate = float(y.mean())
    precision = float(y[sel].mean())
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "base_rate": base_rate,
        "precision_at_decile": precision,
        "recall_at_decile": float(y[sel].sum() / y.sum()),
        "lift_at_decile": precision / base_rate,
    }


def run_churn_leg(data: ChurnData | None = None, plot: bool = True) -> dict:
    data = data or make_churn()
    train, test = data.train, data.test
    y_train, y_test = train["churn"].to_numpy(), test["churn"].to_numpy()

    variants: dict[str, tuple[object, pd.DataFrame, pd.DataFrame]] = {}
    timings: dict[str, float] = {}

    started = time.perf_counter()
    native = catboost_estimator(native=True).fit(train[FEATURES], y_train)
    timings["catboost_native"] = time.perf_counter() - started
    variants["catboost_native"] = (native, test[FEATURES], train[FEATURES])

    started = time.perf_counter()
    monotone = catboost_estimator(native=True, monotone=True).fit(train[FEATURES], y_train)
    timings["catboost_monotone"] = time.perf_counter() - started
    variants["catboost_monotone"] = (monotone, test[FEATURES], train[FEATURES])

    started = time.perf_counter()
    numeric = catboost_estimator(native=False).fit(_coded(train), y_train)
    timings["catboost_numeric"] = time.perf_counter() - started
    variants["catboost_numeric"] = (numeric, _coded(test), _coded(train))

    started = time.perf_counter()
    lgbm = lightgbm_estimator().fit(_lgbm_frame(train), y_train)
    timings["lightgbm_native"] = time.perf_counter() - started
    variants["lightgbm_native"] = (lgbm, _lgbm_frame(test), _lgbm_frame(train))

    scores: dict[str, dict] = {}
    predictions: dict[str, np.ndarray] = {}
    for name, (model, X_test, _) in variants.items():
        proba = np.asarray(model.predict_proba(X_test))[:, 1]
        predictions[name] = proba
        scores[name] = _metrics(y_test, proba)

    shap_block = _explain(monotone, test, plot=plot)

    return {
        "n": {"train": int(len(train)), "test": int(len(test))},
        "churn_rate": float(y_test.mean()),
        "models": scores,
        "recommended": "catboost_monotone",
        "monotone_auc_cost": scores["catboost_native"]["roc_auc"]
        - scores["catboost_monotone"]["roc_auc"],
        "numeric_cat_auc_cost": scores["catboost_native"]["roc_auc"]
        - scores["catboost_numeric"]["roc_auc"],
        "shap_top10": shap_block["top10"],
        "shap_top5_order": shap_block["top5"],
        "fit_seconds": timings,
    }


def _plot_ready(df: pd.DataFrame) -> pd.DataFrame:
    out = df[FEATURES].copy()
    for col, levels in CATEGORY_LEVELS.items():
        out[col] = pd.Categorical(out[col], categories=levels).codes
    return out


def _explain(model: CatBoostClassifier, test: pd.DataFrame, plot: bool) -> dict:
    sample = test.sample(n=min(SHAP_SAMPLE, len(test)), random_state=SEED).reset_index(drop=True)
    pool = Pool(sample[FEATURES], cat_features=CATEGORICAL)
    values = model.get_feature_importance(pool, type="ShapValues")
    contributions, base_value = values[:, :-1], float(values[0, -1])

    importance = pd.DataFrame(
        {"feature": FEATURES, "mean_abs_shap": np.abs(contributions).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    importance.to_csv(out / "churn_shap_importance.csv", index=False)

    top10 = importance["feature"].head(10).tolist()
    top5 = importance["feature"].head(5).tolist()

    if plot:
        _plot_shap(contributions, _plot_ready(sample), sample, base_value, importance)

    return {"top10": top10, "top5": top5, "base_value": base_value}


def _plot_shap(
    contributions: np.ndarray,
    X_plot: pd.DataFrame,
    X_raw: pd.DataFrame,
    base_value: float,
    importance: pd.DataFrame,
) -> None:
    figures = Path("docs/figures")
    figures.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 10,
        }
    )

    shap.summary_plot(
        contributions,
        X_plot,
        feature_names=list(FEATURES),
        max_display=10,
        show=False,
        plot_size=(8.6, 5.2),
    )
    fig = plt.gcf()
    fig.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(figures / "churn_shap_summary.png", dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    riskiest = int(np.argmax(contributions.sum(axis=1)))
    explanation = shap.Explanation(
        values=contributions[riskiest],
        base_values=base_value,
        data=np.array([str(v) for v in X_raw.iloc[riskiest]], dtype=object),
        feature_names=list(FEATURES),
    )
    shap.plots.waterfall(explanation, max_display=10, show=False)
    fig = plt.gcf()
    fig.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(
        figures / "churn_shap_waterfall.png", dpi=160, facecolor="white", bbox_inches="tight"
    )
    plt.close(fig)

    # A plain top-10 bar chart, because the beeswarm is unreadable at README width.
    top = importance.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#2a6f97")
    ax.set_xlabel("средний |SHAP|, единицы логита (log-odds)")
    ax.set_title("Что двигает отток: топ-10 признаков", loc="left", color="#1b1f24")
    ax.grid(axis="x", alpha=0.2)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures / "churn_shap_top10.png", dpi=160, facecolor="white")
    plt.close(fig)


__all__ = ["run_churn_leg", "make_churn", "NUMERIC"]
