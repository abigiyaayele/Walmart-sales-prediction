"""Features. Calendar features are known years ahead; driver features are not."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

EASTER_SHOPPING_DAYS = 14


def easter_dates(events: pd.DataFrame) -> dict[int, pd.Timestamp]:
    easter = events.loc[events["event"] == "Easter Sunday", "date"]
    return {date.year: date for date in easter}


def easter_share(months: pd.PeriodIndex, easters: dict[int, pd.Timestamp]) -> np.ndarray:
    """Share of the two weeks before Easter that falls in each month.

    Easter moves between March and April, and spring clothing sales move with it.
    """
    missing = sorted(set(months.year) - set(easters))
    if missing:
        raise ValueError(f"no Easter date for {missing}")
    shares = []
    for month in months:
        days = pd.date_range(end=easters[month.year], periods=EASTER_SHOPPING_DAYS + 1)[:-1]
        shares.append(float((days.to_period("M") == month).mean()))
    return np.array(shares)


def weekend_days(months: pd.PeriodIndex) -> np.ndarray:
    return np.array(
        [
            (pd.date_range(m.start_time, m.end_time.normalize()).dayofweek >= 5).sum()
            for m in months
        ],
        dtype=float,
    )


def calendar_features(
    months: pd.PeriodIndex, easters: dict[int, pd.Timestamp], origin: pd.Period
) -> pd.DataFrame:
    """Trend, month of year, Easter timing and weekend days."""
    features = pd.DataFrame(index=months)
    features["trend"] = [(month - origin).n / 12 for month in months]
    for number in range(1, 13):
        features[f"month_{number}"] = (months.month == number).astype(float)
    features["easter_share"] = easter_share(months, easters)
    features["weekend_days"] = weekend_days(months)
    return features


def fill_gaps(sales: pd.DataFrame) -> pd.DataFrame:
    """Fill missing months from the same window's trend and seasonal pattern.

    Only for models that cannot accept gaps. Callers pass a training window, so
    nothing after the forecast date is used, and filled values are never scored.
    """
    filled = sales.copy()
    position = np.arange(len(sales)) / 12
    seasons = pd.get_dummies(pd.PeriodIndex(sales.index).month).to_numpy(float)
    design = np.column_stack([position, seasons])
    for column in sales:
        known = sales[column].notna().to_numpy()
        if known.all():
            continue
        coefficients, *_ = np.linalg.lstsq(
            design[known], np.log(sales[column].to_numpy()[known]), rcond=None
        )
        filled.loc[~known, column] = np.exp(design[~known] @ coefficients)
    return filled


def lag_features(
    history: pd.DataFrame, months: Iterable[pd.Period], easters: dict[int, pd.Timestamp]
) -> pd.DataFrame:
    """What is known about each month a year in advance, one row per month and category."""
    index = pd.PeriodIndex(list(months), freq="M")
    logs = np.log(history)
    growth = logs.diff(12)
    recent_growth = growth.rolling(12, min_periods=1).mean()
    last_year = index - 12
    easter_shift = easter_share(index, easters) - easter_share(last_year, easters)
    rows = []
    for code, column in enumerate(history):
        rows.append(
            pd.DataFrame(
                {
                    "month": index,
                    "category": column,
                    "category_code": code,
                    "month_of_year": index.month,
                    "easter_shift": easter_shift,
                    "log_last_year": logs[column].reindex(last_year).to_numpy(),
                    "growth_last_year": growth[column].reindex(last_year).to_numpy(),
                    "recent_growth": recent_growth[column].reindex(last_year).to_numpy(),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)
