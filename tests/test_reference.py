"""Pin the live pipeline to the committed reference.

The README test compares prose to the reference; this one compares the
reference to a fresh run. Together they close both sides: a model change that is
not re-pinned turns this red, and a README edit that is not backed by the
reference turns the other red.

Platform caveat: CatBoost training is not bit-identical across operating systems
and CPUs; on Linux the same lockfile moves Qini by ~3e-4 and the small fit-trek
AUC by ~5e-3. The reference was produced on macOS arm64, so exact equality is
asserted only there. Elsewhere the run is checked against a 1e-2 bound: enough to
catch a real change in the pipeline, not enough to confuse platform drift with a
bug. README numbers stay pinned to the reference regardless of where tests run.

`live` is module-scoped: all three legs run once for the whole module.
"""

from __future__ import annotations

import platform

import pytest

pytestmark = pytest.mark.slow

REFERENCE_PLATFORM = ("Darwin", "arm64")
ON_REFERENCE = (platform.system(), platform.machine()) == REFERENCE_PLATFORM

#: Exact on the machine that produced the pin, a drift bound everywhere else.
TOL = 1e-9 if ON_REFERENCE else 1e-2

#: Top-decile statistics reorder with tiny score changes, so they get a wider
#: bound off-platform. 0.05 still catches a collapsed model: a random ranking
#: would sit ~0.10 below the pinned uplift@10%.
TOL_DECILE = 1e-9 if ON_REFERENCE else 0.05


@pytest.fixture(scope="module")
def live() -> dict:
    from run import run_all

    return run_all(plot=False)


def _check(live: float, pinned: float, label: str) -> None:
    assert live == pytest.approx(pinned, abs=TOL), (
        f"{label}: live {live} != pinned {pinned} (tolerance {TOL})"
    )


def _check_decile(live: float, pinned: float, label: str) -> None:
    assert live == pytest.approx(pinned, abs=TOL_DECILE), (
        f"{label}: live {live} != pinned {pinned} (decile tolerance {TOL_DECILE})"
    )


def _check_order(live: list[str], pinned: list[str], label: str) -> None:
    """Exact ordering on the reference platform; the same set elsewhere.

    Near-ties can swap on another CPU, and the claim that matters is "these are
    the top five drivers", not their internal order on a Linux runner.
    """
    if ON_REFERENCE:
        assert live[:5] == pinned[:5], f"{label}: {live[:5]} != {pinned[:5]}"
    else:
        assert set(live[:5]) == set(pinned[:5]), f"{label}: {live[:5]} != {pinned[:5]}"


def test_uplift_leg_matches_reference(live: dict, reference: dict) -> None:
    uplift, pinned = live["uplift"], reference["uplift"]

    _check(uplift["ate_true"], pinned["ate_true"], "true ATE")
    _check(uplift["aov"], pinned["aov"], "AOV")
    for model in ("catboost_t", "catboost_s", "lightgbm_t"):
        _check(uplift["models"][model]["qini"], pinned["models"][model]["qini"], f"{model} qini")
        _check_decile(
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
        _check_decile(
            churn["models"][model]["recall_at_decile"],
            pinned["models"][model]["recall_at_decile"],
            f"{model} recall@10%",
        )
    _check_order(churn["shap_top5_order"], pinned["shap_top5_order"], "churn SHAP")


def test_fittrek_leg_matches_reference(live: dict, reference: dict) -> None:
    fittrek, pinned = live["fittrek"], reference["fittrek"]

    _check(fittrek["metrics"]["roc_auc"], pinned["metrics"]["roc_auc"], "fittrek AUC")
    _check(fittrek["metrics"]["pr_auc"], pinned["metrics"]["pr_auc"], "fittrek PR-AUC")
    _check_decile(
        fittrek["metrics"]["recall_at_decile"],
        pinned["metrics"]["recall_at_decile"],
        "fittrek recall@10%",
    )
    _check_order(fittrek["shap_top5_order"], pinned["shap_top5_order"], "fittrek SHAP")
