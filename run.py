"""CLI: run all three legs and (optionally) re-pin the numbers the README quotes.

Usage:
    uv run python run.py                     # full run, writes figures + reference
    uv run python run.py --no-plot           # skip matplotlib (faster, CI-friendly)
    uv run python run.py --write-reference   # deliberately overwrite the pinned numbers

The reference file is the truth source for `tests/test_readme_numbers.py`. A run
that is not followed by `--write-reference` cannot move a README claim, which is
the point: model changes and claim changes must be separate acts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import catboost
import lightgbm
import shap
import sklift

from src.churn_leg import run_churn_leg
from src.fittrek_leg import run_fittrek_leg
from src.uplift_leg import run_uplift_leg

REFERENCE = Path("reference/metrics_reference.json")


def run_all(plot: bool = True) -> dict:
    return {
        "meta": {
            "seed": 42,
            "versions": {
                "catboost": catboost.__version__,
                "lightgbm": lightgbm.__version__,
                "scikit-uplift": sklift.__version__,
                "shap": shap.__version__,
            },
        },
        "uplift": run_uplift_leg(plot=plot),
        "churn": run_churn_leg(plot=plot),
        "fittrek": run_fittrek_leg(plot=plot),
    }


def write_reference(results: dict) -> Path:
    REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    REFERENCE.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return REFERENCE


def _summary(results: dict) -> str:
    up, ch = results["uplift"], results["churn"]
    lines = [
        f"uplift  n_test={up['n']['test']}  true ATE={up['ate_true']:.4f}  "
        f"observed={up['ate_observed']:.4f}  AOV={up['aov']:.1f} RUB",
    ]
    for name, m in up["models"].items():
        lines.append(
            f"  {name:12s} qini={m['qini']:.4f} "
            f"[{m['qini_ci']['lo']:.4f}, {m['qini_ci']['hi']:.4f}]  "
            f"uplift@10%={m['uplift_at_10']:+.4f}  "
            f"profit/10k={m['targeting']['profit_per_10k']:+.0f} RUB"
        )
    lines.append(
        f"  oracle       qini={up['oracle']['qini']:.4f}  "
        f"uplift@10%={up['oracle']['uplift_at_10']:+.4f}"
    )
    lines.append("")
    lines.append(f"churn   n_test={ch['n']['test']}  rate={ch['churn_rate']:.3f}")
    for name, m in ch["models"].items():
        lines.append(
            f"  {name:18s} auc={m['roc_auc']:.4f}  pr_auc={m['pr_auc']:.4f}  "
            f"recall@10%={m['recall_at_decile']:.3f}  lift@10%={m['lift_at_decile']:.2f}"
        )
    lines.append("  shap top-5: " + ", ".join(ch["shap_top5_order"]))
    ft = results["fittrek"]
    m = ft["metrics"]
    lines.append("")
    lines.append(
        f"fittrek n={ft['n']['rows']} pos={ft['n']['positives']}  "
        f"OOF AUC={m['roc_auc']:.3f} [{m['auc_ci']['lo']:.3f}, {m['auc_ci']['hi']:.3f}]  "
        f"PR-AUC={m['pr_auc']:.3f}  recall@10%={m['recall_at_decile']:.3f}"
    )
    lines.append("  shap top-5: " + ", ".join(ft["shap_top5_order"]))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="CatBoost vs LightGBM bake-off.")
    ap.add_argument("--no-plot", action="store_true", help="skip matplotlib figures")
    ap.add_argument(
        "--write-reference",
        action="store_true",
        help="overwrite reference/metrics_reference.json with this run's numbers",
    )
    args = ap.parse_args()

    results = run_all(plot=not args.no_plot)
    print(_summary(results))
    if args.write_reference:
        print(f"[wrote {write_reference(results)}]")


if __name__ == "__main__":
    main()
