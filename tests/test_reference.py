"""Pin the live pipeline to the committed reference.

The README test compares prose to the reference; this one compares the
reference to a fresh run. Together they close both sides: a model change that is
not re-pinned turns this red, and a README edit that is not backed by the
reference turns the other red.

`live` is module-scoped: all three legs run once for the whole module.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def live() -> dict:
    from run import run_all

    return run_all(plot=False)


def _check(live: float, pinned: float, label: str) -> None:
    assert live == pytest.approx(pinned, abs=1e-9), f"{label}: live {live} != pinned {pinned}"


def test_uplift_leg_matches_reference(live: dict, reference: dict) -> None:
    uplift, pinned = live["uplift"], reference["uplift"]

    _check(uplift["ate_true"], pinned["ate_true"], "true ATE")
    _check(uplift["aov"], pinned["aov"], "AOV")
    for model in ("catboost_t", "catboost_s", "lightgbm_t"):
        _check(uplift["models"][model]["qini"], pinned["models"][model]["qini"], f"{model} qini")
        _check(
            uplift["models"][model]["uplift_at_10"],
            pinned["models"][model]["uplift_at_10"],
            f"{model} uplift@10%",
        )
    _check(uplift["oracle"]["qini"], pinned["oracle"]["qini"], "oracle qini")


def test_churn_leg_matches_reference(live: dict, reference: dict) -> None:
    churn, pinned = live["churn"], reference["churn"]

    _check(churn["churn_rate"], pinned["churn_rate"], "churn rate")
    for model in ("catboost_native", "catboost_monotone", "catboost_numeric", "lightgbm_native"):
        _check(
            churn["models"][model]["roc_auc"], pinned["models"][model]["roc_auc"], f"{model} auc"
        )
        _check(
            churn["models"][model]["recall_at_decile"],
            pinned["models"][model]["recall_at_decile"],
            f"{model} recall@10%",
        )
    assert churn["shap_top5_order"] == pinned["shap_top5_order"]


def test_fittrek_leg_matches_reference(live: dict, reference: dict) -> None:
    fittrek, pinned = live["fittrek"], reference["fittrek"]

    _check(fittrek["metrics"]["roc_auc"], pinned["metrics"]["roc_auc"], "fittrek AUC")
    _check(fittrek["metrics"]["pr_auc"], pinned["metrics"]["pr_auc"], "fittrek PR-AUC")
    _check(
        fittrek["metrics"]["recall_at_decile"],
        pinned["metrics"]["recall_at_decile"],
        "fittrek recall@10%",
    )
    assert fittrek["shap_top5_order"] == pinned["shap_top5_order"]
