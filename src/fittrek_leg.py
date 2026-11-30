"""Trial-to-paid leg on the fit-trek project (existing dataset, not the generator).

The question is the one a retention team actually owns: a trial has started, the
user has a week of history, and the team decides whom to nudge. Every feature is
measured strictly before the trial start, so the subscription (6-17 days after
registration) cannot leak into the inputs.

Why 5-fold OOF instead of one holdout: 999 trial users with 190 purchases is
small, and a single 20% test split moves AUC by ~0.05 depending on the seed.
Out-of-fold predictions use every row for scoring while keeping each prediction
out of its own fold's training.

Why depth 3: with 190 positives, deeper trees memorise the funnel steps. The
depth sweep in the README shows the cost, not a tuned win.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

DATA = Path("data/fittrek_trial_features.csv.gz")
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
SEED = 42
N_SPLITS = 5
DEPTH = 3
TOP_DECILE = 0.1


def _model(depth: int = DEPTH) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=500,
        depth=depth,
        learning_rate=0.05,
        l2_leaf_reg=3.0,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=SEED,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
        cat_features=CATEGORICAL,
    )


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


def _bootstrap_auc(y: np.ndarray, p: np.ndarray, n_boot: int = 1_000, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            draws[i] = np.nan
            continue
        draws[i] = roc_auc_score(y[idx], p[idx])
    draws = draws[~np.isnan(draws)]
    return {
        "mean": float(draws.mean()),
        "lo": float(np.percentile(draws, 2.5)),
        "hi": float(np.percentile(draws, 97.5)),
    }


def _depth_sweep(df: pd.DataFrame, depths: tuple[int, ...] = (3, 4, 6)) -> dict[str, float]:
    """Show what depth buys and costs, instead of asserting one number."""
    X, y = df[FEATURES], df["y"].to_numpy()
    out: dict[str, float] = {}
    for depth in depths:
        oof = np.zeros(len(df))
        for tr, te in StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED).split(X, y):
            model = _model(depth).fit(X.iloc[tr], y[tr])
            oof[te] = model.predict_proba(X.iloc[te])[:, 1]
        out[str(depth)] = float(roc_auc_score(y, oof))
    return out


def run_fittrek_leg(plot: bool = True) -> dict:
    df = pd.read_csv(DATA)
    X, y = df[FEATURES], df["y"].to_numpy()

    oof = np.zeros(len(df))
    for tr, te in StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED).split(X, y):
        model = _model().fit(X.iloc[tr], y[tr])
        oof[te] = model.predict_proba(X.iloc[te])[:, 1]

    metrics = _metrics(y, oof)
    metrics["auc_ci"] = _bootstrap_auc(y, oof)

    final = _model().fit(X, y)
    shap_block = _explain(final, df, plot=plot)

    return {
        "n": {"rows": int(len(df)), "positives": int(y.sum())},
        "folds": N_SPLITS,
        "depth": DEPTH,
        "metrics": metrics,
        "depth_sweep_auc": _depth_sweep(df),
        "shap_top10": shap_block["top10"],
        "shap_top5_order": shap_block["top5"],
        "shap_top5_share": shap_block["top5_share"],
    }


def _explain(model: CatBoostClassifier, df: pd.DataFrame, plot: bool) -> dict:
    pool = Pool(df[FEATURES], cat_features=CATEGORICAL)
    values = model.get_feature_importance(pool, type="ShapValues")
    contributions = values[:, :-1]

    importance = pd.DataFrame(
        {"feature": FEATURES, "mean_abs_shap": np.abs(contributions).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)
    outputs = Path("outputs")
    outputs.mkdir(exist_ok=True)
    importance.to_csv(outputs / "fittrek_shap_importance.csv", index=False)

    total = float(np.abs(contributions).mean(axis=0).sum())
    top5_share = float(importance["mean_abs_shap"].head(5).sum() / total)

    if plot:
        _plot_shap(contributions, df, importance)

    return {
        "top10": importance["feature"].head(10).tolist(),
        "top5": importance["feature"].head(5).tolist(),
        "top5_share": top5_share,
    }


def _plot_ready(df: pd.DataFrame) -> pd.DataFrame:
    out = df[FEATURES].copy()
    for col in CATEGORICAL:
        out[col] = pd.Categorical(out[col]).codes
    return out


def _plot_shap(contributions: np.ndarray, df: pd.DataFrame, importance: pd.DataFrame) -> None:
    figures = Path("docs/figures")
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10})

    shap.summary_plot(
        contributions,
        _plot_ready(df),
        feature_names=FEATURES,
        max_display=10,
        show=False,
        plot_size=(8.4, 4.8),
    )
    fig = plt.gcf()
    fig.tight_layout()
    fig.savefig(figures / "fittrek_shap_summary.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    top = importance.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#2a6f97")
    ax.set_xlabel("средний |SHAP|, единицы логита (log-odds)")
    ax.set_title("Кто купит после триала: топ-10 признаков", loc="left")
    ax.grid(axis="x", alpha=0.2)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures / "fittrek_shap_top10.png", dpi=160)
    plt.close(fig)


__all__ = ["run_fittrek_leg", "FEATURES", "CATEGORICAL"]
