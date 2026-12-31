"""Compare the competition data with US Census retail sales, and score 2014 against them.

Two of the three categories follow the Census series for the whole of US clothing stores
almost exactly. For those two, the Census figures for 2014 are a real test of a forecast
that was finished before anyone here had looked at them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from walmart_forecast.data import DataError
from walmart_forecast.evaluation import score
from walmart_forecast.intervals import coverage_of

SERIES = {
    "WomenClothing": "MRTSSM44812USN",
    "MenClothing": "MRTSSM44811USN",
    "OtherClothing": "MRTSSM44819USN",
}
# The two series count as the same if their ratio hardly moves. Census revises old
# figures by a few percent, so an exact match is not expected.
SAME_SERIES_SPREAD = 0.02


def load_census(path: Path) -> pd.DataFrame:
    """Census sales in million dollars, one column per category."""
    raw = pd.read_csv(path)
    missing = {"month", *SERIES.values()} - set(raw.columns)
    if missing:
        raise DataError(f"{path.name}: missing columns {sorted(missing)}")
    months = pd.PeriodIndex(raw["month"], freq="M", name="month")
    census = pd.DataFrame({c: raw[s].to_numpy(float) for c, s in SERIES.items()}, index=months)
    if census.isna().any().any() or not census.index.is_unique:
        raise DataError(f"{path.name}: values are missing or months repeated")
    return census


def compare(sales: pd.DataFrame, census: pd.DataFrame) -> pd.DataFrame:
    """Ratio of the competition's numbers to the Census numbers, per category."""
    overlap = census.reindex(sales.index)
    ratio = sales / overlap
    return pd.DataFrame(
        {
            "correlation": {c: sales[c].corr(overlap[c]) for c in sales},
            "ratio": ratio.mean(),
            "ratio_low": ratio.min(),
            "ratio_high": ratio.max(),
            "same_series": ratio.std() / ratio.mean() < SAME_SERIES_SPREAD,
        }
    )


def score_forecast(
    monthly: pd.DataFrame, sales: pd.DataFrame, census: pd.DataFrame, category: str
) -> dict[str, float]:
    """Score one category's forecast against Census sales, put on the competition's scale.

    The scale is the average ratio over the last year of sales, so it uses nothing from
    the forecast year.
    """
    last_year = sales[category].iloc[-12:]
    scale = (last_year / census[category].reindex(last_year.index)).mean()
    rows = monthly[monthly["category"] == category]
    months = pd.PeriodIndex(rows["month"])
    rows = rows.assign(actual=census[category].reindex(months).to_numpy() * scale)
    # Months with no sales a year earlier are left out of both scores.
    repeated = sales[category].reindex(months - 12).to_numpy()
    comparable = ~np.isnan(repeated)
    own = score(rows[comparable])
    baseline = score(rows.assign(forecast=repeated)[comparable])
    return {
        "wape": own["wape"],
        "baseline_wape": baseline["wape"],
        "total_error": own["bias"],
        "baseline_total_error": baseline["bias"],
        "months": int(comparable.sum()),
        "range_coverage": coverage_of(rows),
    }


def check(sales: pd.DataFrame, monthly: pd.DataFrame, path: Path) -> dict[str, Any]:
    census = load_census(path)
    table = compare(sales, census)
    result: dict[str, Any] = {}
    for category, row in table.iterrows():
        entry: dict[str, Any] = {name: float(row[name]) for name in table.columns[:4]}
        entry["same_series"] = bool(row["same_series"])
        if entry["same_series"]:
            entry["forecast_year"] = score_forecast(monthly, sales, census, str(category))
        result[str(category)] = entry
    return result
