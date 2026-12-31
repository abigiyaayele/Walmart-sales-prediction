"""Descriptive analysis: seasonality, growth, Easter, and links with outside drivers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from walmart_forecast.data import Dataset
from walmart_forecast.features import easter_dates, easter_share


def seasonal_index(sales: pd.DataFrame) -> pd.DataFrame:
    """Typical month relative to that year's average month (1.0 = average).

    Years with a gap are skipped for that category, because their average is unknown.
    """
    years = pd.PeriodIndex(sales.index).year
    complete = sales.groupby(years).transform("count") == 12
    ratio = (sales / sales.groupby(years).transform("mean")).where(complete)
    index = ratio.groupby(pd.PeriodIndex(sales.index).month).mean()
    index.index.name = "month"
    return index


def yearly_growth(sales: pd.DataFrame) -> pd.DataFrame:
    """Growth over the previous year, using only months known in both years."""
    previous = sales.shift(12)
    both = sales.notna() & previous.notna()
    years = pd.PeriodIndex(sales.index).year
    growth = sales.where(both).groupby(years).sum() / previous.where(both).groupby(years).sum() - 1
    growth.index.name = "year"
    return growth.iloc[1:]


def easter_effect(data: Dataset) -> pd.DataFrame:
    """Change in monthly sales when all pre-Easter shopping falls in the month.

    Log sales on year, month and Easter timing, with errors that allow for
    autocorrelation. P-values are Holm-adjusted for the three categories.
    """
    months = pd.PeriodIndex(data.sales.index)
    design = pd.concat(
        [
            pd.Series(easter_share(months, easter_dates(data.events)), months, name="easter"),
            pd.get_dummies(pd.Series(months.month, months), prefix="m", dtype=float),
            pd.get_dummies(
                pd.Series(months.year, months), prefix="y", drop_first=True, dtype=float
            ),
        ],
        axis=1,
    )
    rows = []
    for category in map(str, data.sales):
        known = data.sales[category].notna()
        fit = sm.OLS(np.log(data.sales.loc[known, category]), design[known]).fit(
            cov_type="HAC", cov_kwds={"maxlags": 3, "use_correction": True}, use_t=True
        )
        low, high = np.expm1(fit.conf_int().loc["easter"])
        rows.append(
            {
                "category": category,
                "effect": float(np.expm1(fit.params["easter"])),
                "low": float(low),
                "high": float(high),
                "p_value": float(fit.pvalues["easter"]),
            }
        )
    result = pd.DataFrame(rows)
    result["p_adjusted"] = multipletests(result["p_value"], method="holm")[1]
    return result


def driver_links(data: Dataset) -> pd.DataFrame:
    """Correlation of sales with each driver, in levels and in yearly changes.

    Two series that both rise over time correlate even when unrelated. Comparing each
    month with the same month a year earlier removes the shared trend and seasons.
    P-values allow for the overlap between neighbouring yearly changes.
    """
    drivers = data.macro.join(data.weather).reindex(data.sales.index)
    log_sales = np.log(data.sales)
    level = (log_sales - log_sales.mean()).mean(axis=1)
    growth = log_sales.diff(12).mean(axis=1).dropna()
    rows = []
    for name in drivers:
        change = drivers[name].diff(12).reindex(growth.index)
        fit = sm.OLS(growth, sm.add_constant(change)).fit(
            cov_type="HAC", cov_kwds={"maxlags": 11, "use_correction": True}, use_t=True
        )
        rows.append(
            {
                "driver": name,
                "level_correlation": float(level.corr(drivers[name])),
                "change_correlation": float(growth.corr(change)),
                "p_value": float(fit.pvalues[name]),
            }
        )
    result = pd.DataFrame(rows)
    result["p_adjusted"] = multipletests(result["p_value"], method="holm")[1]
    return result
