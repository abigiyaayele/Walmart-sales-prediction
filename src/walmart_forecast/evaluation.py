"""Backtests that copy real use: train up to a month, forecast the next twelve."""

from __future__ import annotations

import numpy as np
import pandas as pd

from walmart_forecast.models import ModelFactory, future_months


def backtest(
    factory: ModelFactory,
    sales: pd.DataFrame,
    origins: pd.PeriodIndex,
    horizon: int,
) -> pd.DataFrame:
    """Forecast from each origin using only sales up to and including that month.

    Returns one row per origin, target month and category. Months whose real sales are
    missing keep a NaN actual, and no score counts them.
    """
    results = []
    for origin in origins:
        train = sales.loc[:origin]
        months = future_months(train, horizon)
        forecast = factory().fit(train).predict(months)
        rows = forecast.rename_axis("month").reset_index()
        rows = rows.melt("month", var_name="category", value_name="forecast")
        actual = sales.reindex(months).rename_axis("month").reset_index()
        rows["actual"] = actual.melt("month")["value"]
        rows.insert(0, "origin", pd.Series(origin, index=rows.index))
        rows.insert(2, "step", [(month - origin).n for month in rows["month"]])
        results.append(rows)
    return pd.concat(results, ignore_index=True)


def selection_origins(
    sales: pd.DataFrame, min_train_months: int, horizon: int, last_target: pd.Period
) -> pd.PeriodIndex:
    """Every origin with enough history whose full horizon ends by `last_target`."""
    first = sales.index[0] + min_train_months - 1
    last = last_target - horizon
    if last < first:
        raise ValueError("not enough history for one backtest")
    return pd.period_range(first, last, freq="M")


def score(rows: pd.DataFrame) -> dict[str, float]:
    """Errors in thousand dollars, except `wape` and `bias`, which are shares of sales."""
    scored = rows.dropna(subset=["actual"])
    error = scored["forecast"] - scored["actual"]
    total = scored["actual"].sum()
    return {
        "mae": float(error.abs().mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "wape": float(error.abs().sum() / total),
        "bias": float(error.sum() / total),
        "n": len(scored),
    }


def compare_with_baseline(
    model: pd.DataFrame, baseline: pd.DataFrame, seed: int, draws: int = 10_000
) -> dict[str, float]:
    """Reduction in MAE against the baseline, with a 95% bootstrap interval.

    Whole months are resampled because the three categories share the same shocks.
    """
    keys = ["origin", "month", "category"]
    paired = model.merge(baseline, on=keys, suffixes=("", "_baseline")).dropna(subset=["actual"])
    gain = (paired["forecast_baseline"] - paired["actual"]).abs() - (
        paired["forecast"] - paired["actual"]
    ).abs()
    by_month = gain.groupby(paired["month"]).agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    picks = by_month[rng.integers(0, len(by_month), size=(draws, len(by_month)))].sum(axis=1)
    low, high = np.quantile(picks[:, 0] / picks[:, 1], [0.025, 0.975])
    return {"mae_reduction": float(gain.mean()), "low": float(low), "high": float(high)}
