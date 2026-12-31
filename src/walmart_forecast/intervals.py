"""Likely ranges, taken from the errors the model really made in its backtests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MAX_COVERAGE = 0.9


@dataclass(frozen=True)
class ErrorHistory:
    """Sizes of past errors, as |log(actual / forecast)|, pooled over categories.

    Ratios keep a range proportional to the forecast, so December gets a wider range
    in dollars than January. Backtests from neighbouring months overlap, so hundreds of
    errors hold only a few independent ones. `independent` counts one per category and
    year of real sales, and fewer independent errors give a wider range.
    """

    sizes: np.ndarray
    independent: float

    @classmethod
    def from_backtest(cls, rows: pd.DataFrame, years: float | None = None) -> ErrorHistory:
        """`years` of distinct real sales are counted from monthly rows if not given."""
        scored = rows.dropna(subset=["actual"])
        if scored.empty:
            raise ValueError("a range needs at least one past error")
        years = scored["month"].nunique() / 12 if years is None else years
        sizes = np.abs(np.log(scored["actual"] / scored["forecast"])).to_numpy()
        return cls(sizes, years * scored["category"].nunique())

    def width(self, coverage: float) -> float:
        """Largest expected |log(actual / forecast)| with probability `coverage`.

        This is the conformal quantile, corrected with the independent sample size.
        """
        if not 0 < coverage <= MAX_COVERAGE:
            raise ValueError(f"coverage must be above 0 and at most {MAX_COVERAGE}, got {coverage}")
        level = min(1.0, coverage * (self.independent + 1) / self.independent)
        return float(np.quantile(self.sizes, level))

    def add_range(self, forecast: pd.DataFrame, coverage: float) -> pd.DataFrame:
        factor = np.exp(self.width(coverage))
        return forecast.assign(
            low=forecast["forecast"] / factor, high=forecast["forecast"] * factor
        )


def by_period(rows: pd.DataFrame, frequency: str) -> pd.DataFrame:
    """Sum monthly backtest rows to quarters ("Q") or years ("Y").

    A month without a real value is left out of both the forecast and the actual
    total, so the two stay comparable.
    """
    scored = rows.dropna(subset=["actual"])
    scored = scored.assign(month=pd.PeriodIndex(scored["month"]).asfreq(frequency))
    return (
        scored.groupby(["origin", "month", "category"])[["forecast", "actual"]].sum().reset_index()
    )


def coverage_of(rows: pd.DataFrame) -> float:
    scored = rows.dropna(subset=["actual"])
    return float(scored["actual"].between(scored["low"], scored["high"]).mean())


def rolling_coverage(rows: pd.DataFrame, coverage: float, min_months: int = 12) -> dict[str, float]:
    """How often ranges held when built only from errors already known at each origin."""
    held = []
    for origin, future in rows.groupby("origin"):
        known = rows[(rows["month"] <= origin) & rows["actual"].notna()]
        if known["month"].nunique() < min_months:
            continue
        held.append(coverage_of(ErrorHistory.from_backtest(known).add_range(future, coverage)))
    if not held:
        raise ValueError("no origin has enough past errors")
    return {"coverage": float(np.mean(held)), "origins": len(held)}
