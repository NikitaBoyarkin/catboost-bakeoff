"""Bind every number the README advertises to the committed reference.

Two tables and a handful of prose figures are parsed out of the rendered
markdown, so a re-run that is not followed by `--write-reference` (or a README
edit that is not backed by the reference) fails here instead of shipping a stale
claim.

Tolerances follow the printed precision, not a hidden allowance: a cell printed
to three decimals can differ from the stored float by at most half of the last
printed unit.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
README = REPO_ROOT / "README.md"

#: README label -> key under `reference["uplift"]["models"]`.
UPLIFT_ROWS = {
    "CatBoost, T-learner": "catboost_t",
    "CatBoost, S-learner": "catboost_s",
    "LightGBM, T-learner": "lightgbm_t",
}
#: README label -> key under `reference["churn"]["models"]`.
CHURN_ROWS = {
    "CatBoost, cat_features": "catboost_native",
    "CatBoost + monotone": "catboost_monotone",
    "CatBoost, коды вместо cat_features": "catboost_numeric",
    "LightGBM, category dtype": "lightgbm_native",
}

TOL_QINI = 0.0005
TOL_PCT = 0.0005
TOL_MONEY_K = 0.05
TOL_AUC = 0.00005
TOL_RECALL = 0.0005
TOL_LIFT = 0.005


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _number(text: str) -> float:
    """'0,053', '**15,1%**', '+59,5', '2 450', '−29,5' -> float.

    Comma decimals, a plain/narrow/non-breaking space as a thousands separator,
    unicode minus, markdown bold and units are decoration only.
    """
    cleaned = (
        text.replace("**", "")
        .replace("%", "")
        .replace("\u00a0", "")
        .replace("\u202f", "")
        .replace("\u2009", "")
        .replace("−", "-")
        .replace("тыс.", "")
        .replace("₽", "")
    )
    cleaned = re.sub(r"\s+", "", cleaned)
    return float(cleaned.replace(",", ".").strip("."))


def _percent(text: str) -> float:
    """'15,1%' -> 0.151; a bare number stays on its own scale."""
    value = _number(text)
    return value / 100 if "%" in text else value


def _section(text: str, start: str, end: str) -> str:
    assert start in text, f"README lost its {start!r} heading"
    begin = text.index(start)
    assert end in text[begin:], f"README lost the {end!r} heading that bounds {start!r}"
    return text[begin : text.index(end, begin)]


def _table(section: str) -> tuple[list[str], list[list[str]]]:
    rows: list[list[str]] = []
    for line in section.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if set("".join(cells)) <= set("-: "):
            continue
        rows.append(cells)
    assert rows, "section carries no markdown table"
    return rows[0], rows[1:]


def test_uplift_table_matches_reference(reference: dict) -> None:
    models = reference["uplift"]["models"]
    section = _section(_readme(), "### Uplift", "### Отток")
    header, body = _table(section)
    assert header == ["Модель", "Qini", "uplift@10%", "Прибыль на 10k, тыс. ₽"], header
    assert len(body) == 4, f"expected 3 models + oracle, got {len(body)} rows"

    for cells in body:
        label = cells[0]
        if label.startswith("Оракул"):
            truth = reference["uplift"]["oracle"]["targeting"]
            qini = reference["uplift"]["oracle"]["qini"]
        else:
            assert label in UPLIFT_ROWS, f"README row {label!r} maps to no model"
            key = UPLIFT_ROWS[label]
            truth = models[key]["targeting"]
            qini = models[key]["qini"]

        assert _number(cells[1]) == pytest.approx(qini, abs=TOL_QINI), (
            f"{label}: README Qini {cells[1]} != reference {qini}"
        )
        assert _percent(cells[2]) == pytest.approx(truth["uplift"], abs=TOL_PCT), (
            f"{label}: README uplift@10% {cells[2]} != reference {truth['uplift']}"
        )
        assert _number(cells[3]) == pytest.approx(
            truth["profit_per_10k"] / 1000, abs=TOL_MONEY_K
        ), f"{label}: README profit {cells[3]} != reference {truth['profit_per_10k'] / 1000}"


def test_churn_table_matches_reference(reference: dict) -> None:
    models = reference["churn"]["models"]
    section = _section(_readme(), "### Отток", "### Конверсия")
    header, body = _table(section)
    assert header == ["Модель", "ROC-AUC", "PR-AUC", "Recall@10%", "Lift@10%"], header
    assert len(body) == len(CHURN_ROWS)

    for cells in body:
        assert cells[0] in CHURN_ROWS, f"README row {cells[0]!r} maps to no model"
        truth = models[CHURN_ROWS[cells[0]]]
        assert _number(cells[1]) == pytest.approx(truth["roc_auc"], abs=TOL_AUC)
        assert _number(cells[2]) == pytest.approx(truth["pr_auc"], abs=TOL_AUC)
        assert _percent(cells[3]) == pytest.approx(truth["recall_at_decile"], abs=TOL_RECALL)
        assert _number(cells[4]) == pytest.approx(truth["lift_at_decile"], abs=TOL_LIFT)


def test_headline_numbers_match_reference(reference: dict) -> None:
    text = _readme()
    uplift = reference["uplift"]
    churn = reference["churn"]

    match = re.search(r"Промо на всю базу теряет \*\*([\d,]+) тыс\. ₽\*\*", text)
    assert match, "headline lost the blanket-campaign loss"
    expected = uplift["blanket"]["profit_per_10k"] / 1000
    assert -_number(match.group(1)) == pytest.approx(expected, abs=TOL_MONEY_K), (
        f"README blanket loss {match.group(1)} != reference {expected}"
    )

    match = re.search(r"приносит \*\*\+([\d,]+) тыс\. ₽\*\* с CatBoost", text)
    assert match, "headline lost the CatBoost profit"
    expected = uplift["models"]["catboost_s"]["targeting"]["profit_per_10k"] / 1000
    assert _number(match.group(1)) == pytest.approx(expected, abs=TOL_MONEY_K)

    match = re.search(r"только \*\*\+([\d,]+) тыс\. ₽\*\* с LightGBM", text)
    assert match, "headline lost the LightGBM profit"
    expected = uplift["models"]["lightgbm_t"]["targeting"]["profit_per_10k"] / 1000
    assert _number(match.group(1)) == pytest.approx(expected, abs=TOL_MONEY_K)

    match = re.search(r"\*\*\+([\d,]+)\s*\[\+?([\d,]+); \+?([\d,]+)\]\*\*", text)
    assert match, "headline lost the Qini difference interval"
    diff = uplift["qini_diff_catboost_t_minus_lightgbm_t"]
    assert _number(match.group(1)) == pytest.approx(diff["mean"], abs=TOL_QINI + 0.0005)
    assert _number(match.group(2)) == pytest.approx(diff["lo"], abs=0.0005)
    assert _number(match.group(3)) == pytest.approx(diff["hi"], abs=0.0005)

    match = re.search(r"истинный ATE \*\*([\d,]+)%\*\*", text)
    assert match, "headline lost the true ATE"
    assert _number(match.group(1)) / 100 == pytest.approx(uplift["ate_true"], abs=TOL_PCT)

    match = re.search(r"доля оттока \*\*([\d,]+)%\*\*", text)
    assert match, "churn section lost its base rate"
    assert _number(match.group(1)) / 100 == pytest.approx(churn["churn_rate"], abs=TOL_PCT)


def test_fittrek_table_matches_reference(reference: dict) -> None:
    truth = reference["fittrek"]
    metrics = truth["metrics"]
    section = _section(_readme(), "### Конверсия триала", "## Как это работает")
    header, body = _table(section)
    assert header == ["Метрика", "Значение"], header
    rows = {cells[0]: cells[1] for cells in body}

    assert _number(rows["ROC-AUC (5-fold OOF)"]) == pytest.approx(metrics["roc_auc"], abs=0.0005)
    lo, hi = rows["95% интервал"].replace("**", "").split("–")
    assert _number(lo) == pytest.approx(metrics["auc_ci"]["lo"], abs=0.0005)
    assert _number(hi) == pytest.approx(metrics["auc_ci"]["hi"], abs=0.0005)
    assert _number(rows["PR-AUC"]) == pytest.approx(metrics["pr_auc"], abs=0.0005)
    assert _percent(rows["Recall@10%"]) == pytest.approx(
        metrics["recall_at_decile"], abs=TOL_RECALL
    )
    assert _number(rows["Lift@10%"]) == pytest.approx(metrics["lift_at_decile"], abs=TOL_LIFT)
    assert _percent(rows["Доля покупок"]) == pytest.approx(metrics["base_rate"], abs=TOL_PCT)


def test_fittrek_prose_matches_reference(reference: dict) -> None:
    truth = reference["fittrek"]
    text = _readme()
    section = _section(text, "### Конверсия триала", "## Как это работает")

    match = re.search(r"Пять признаков дают (\d+)% всей SHAP-атрибуции", section)
    assert match, "fittrek section lost its SHAP-share sentence"
    assert int(match.group(1)) / 100 == pytest.approx(truth["shap_top5_share"], abs=0.005)

    tail = section[section.index("SHAP-атрибуции") :]
    quoted = re.findall(r"`([^`]+)`", tail.split(".\n", 1)[0])
    assert quoted[: len(truth["shap_top5_order"])] == truth["shap_top5_order"], (
        f"README quotes {quoted}, model says {truth['shap_top5_order']}"
    )

    sweep = truth["depth_sweep_auc"]
    match = re.search(r"Глубина 3 → \*\*([\d,]+)\*\*", section)
    assert match, "fittrek section lost its depth sentence"
    assert _number(match.group(1)) == pytest.approx(sweep["3"], abs=0.0005)
    for depth in ("4", "6"):
        match = re.search(rf"{depth} → ([\d,]+)", section)
        assert match, f"depth {depth} missing from the sweep sentence"
        assert _number(match.group(1)) == pytest.approx(sweep[depth], abs=0.0005)


def test_shap_ordering_matches_reference(reference: dict) -> None:
    text = _readme()
    assert "Топ-5 по SHAP" in text, "README lost its SHAP sentence"
    tail = text[text.index("Топ-5 по SHAP") :]
    quoted = re.findall(r"`([^`]+)`", tail.split(".\n", 1)[0])
    expected = reference["churn"]["shap_top5_order"]
    assert quoted[: len(expected)] == expected, f"README quotes {quoted}, model says {expected}"
