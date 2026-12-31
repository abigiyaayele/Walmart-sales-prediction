"""Forecasting models with one interface: fit on past sales, predict future months.

Apart from the two seasonal baselines, models work on log sales, because seasonal swings grow with
the level: December adds far more dollars to women's clothing than to men's, but a
similar percentage.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Literal, Protocol, Self

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from walmart_forecast.data import Dataset
from walmart_forecast.features import calendar_features, easter_dates, fill_gaps, lag_features


class Forecaster(Protocol):
    def fit(self, sales: pd.DataFrame) -> Self: ...
    def predict(self, months: pd.PeriodIndex) -> pd.DataFrame: ...


ModelFactory = Callable[[], Forecaster]


def future_months(sales: pd.DataFrame, horizon: int) -> pd.PeriodIndex:
    return pd.period_range(sales.index[-1] + 1, periods=horizon, freq="M", name="month")


class SeasonalNaive:
    """Same month last year, optionally scaled by the latest yearly growth."""

    def __init__(self, growth: bool = False) -> None:
        self.growth = growth

    def fit(self, sales: pd.DataFrame) -> Self:
        self.history_ = fill_gaps(sales)
        years = self.history_.iloc[-24:]
        self.growth_ = years.iloc[12:].sum() / years.iloc[:12].sum()
        return self

    def predict(self, months: pd.PeriodIndex) -> pd.DataFrame:
        last_year = self.history_.reindex(months - 12)
        if last_year.isna().any().any():
            raise ValueError("this model forecasts at most 12 months ahead")
        forecast = last_year * self.growth_ if self.growth else last_year
        return forecast.set_axis(months)


class AverageGrowth:
    """Same month last year, scaled by the average yearly growth in the whole history.

    One growth rate for all categories, so it rests on every month available. This is
    what the boosted trees reduce to when they are kept very small.
    """

    def fit(self, sales: pd.DataFrame) -> Self:
        self.history_ = fill_gaps(sales)
        self.growth_ = float(np.exp(np.nanmean(np.log(sales).diff(12))))
        return self

    def predict(self, months: pd.PeriodIndex) -> pd.DataFrame:
        last_year = self.history_.reindex(months - 12)
        if last_year.isna().any().any():
            raise ValueError("this model forecasts at most 12 months ahead")
        return (last_year * self.growth_).set_axis(months)


class HoltWinters:
    """Exponential smoothing with a damped trend: recent months count more than old ones."""

    def fit(self, sales: pd.DataFrame) -> Self:
        self.end_ = sales.index[-1]
        self.results_ = {}
        for column, series in np.log(fill_gaps(sales)).items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                self.results_[column] = ExponentialSmoothing(
                    series.to_numpy(),
                    trend="add",
                    damped_trend=True,
                    seasonal="add",
                    seasonal_periods=12,
                ).fit()
        return self

    def predict(self, months: pd.PeriodIndex) -> pd.DataFrame:
        steps = [(month - self.end_).n - 1 for month in months]
        return pd.DataFrame(
            {
                column: np.exp(result.forecast(max(steps) + 1)[steps])
                for column, result in self.results_.items()
            },
            index=months,
        )


class Sarima:
    """The 'airline' model, SARIMA(0,1,1)(0,1,1)12. It handles missing months directly."""

    def fit(self, sales: pd.DataFrame) -> Self:
        self.end_ = sales.index[-1]
        self.results_ = {}
        for column, series in np.log(sales).items():
            model = SARIMAX(series.to_numpy(), order=(0, 1, 1), seasonal_order=(0, 1, 1, 12))
            with warnings.catch_warnings():
                # Two-year windows are short for this model; the backtest shows the cost.
                warnings.simplefilter("ignore", ConvergenceWarning)
                warnings.simplefilter("ignore", UserWarning)
                self.results_[column] = model.fit(disp=False)
        return self

    def predict(self, months: pd.PeriodIndex) -> pd.DataFrame:
        steps = [(month - self.end_).n - 1 for month in months]
        return pd.DataFrame(
            {
                column: np.exp(result.forecast(max(steps) + 1)[steps])
                for column, result in self.results_.items()
            },
            index=months,
        )


DriverMode = Literal["none", "frozen", "hindsight"]


class CalendarRidge:
    """Ridge regression on trend, month, Easter timing and weekend days, per category.

    `drivers` adds the economy and weather in two ways:
    - "frozen": what a planner really has. The economy stays at its last known value
      and weather is the usual weather for the month.
    - "hindsight": the values that later happened. Impossible in practice, so it only
      shows the most these drivers could add.
    """

    def __init__(self, data: Dataset, alpha: float = 1.0, drivers: DriverMode = "none") -> None:
        self.easters = easter_dates(data.events)
        self.alpha = alpha
        self.drivers = drivers
        self.external = data.macro.join(data.weather, how="inner") if drivers != "none" else None
        self.weather_names = list(data.weather.columns)

    def _features(self, months: pd.PeriodIndex) -> pd.DataFrame:
        features = calendar_features(months, self.easters, self.end_)
        if self.external is None:
            return features
        external = self.external.reindex(months)
        if self.drivers == "frozen":
            known = self.external.loc[self.start_ : self.end_]
            future = months > self.end_
            external.loc[future] = known.iloc[-1].to_numpy()
            usual = known[self.weather_names].groupby(pd.PeriodIndex(known.index).month).mean()
            external.loc[future, self.weather_names] = usual.loc[months[future].month].to_numpy()
        return features.join(external)

    def fit(self, sales: pd.DataFrame) -> Self:
        self.start_, self.end_ = sales.index[0], sales.index[-1]
        features = self._features(pd.PeriodIndex(sales.index))
        self.models_: dict[str, Pipeline] = {}
        for column in map(str, sales):
            known = sales[column].notna()
            model = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
            self.models_[column] = model.fit(features[known], np.log(sales.loc[known, column]))
        return self

    def predict(self, months: pd.PeriodIndex) -> pd.DataFrame:
        features = self._features(months)
        return pd.DataFrame(
            {column: np.exp(model.predict(features)) for column, model in self.models_.items()},
            index=months,
        )


class GrowthBoosting:
    """Gradient-boosted trees that predict growth over the same month last year.

    Trees cannot predict values above those they were trained on, so they learn the
    growth rate instead of the sales level.
    """

    def __init__(self, data: Dataset, trees: int = 100, seed: int = 42) -> None:
        self.easters = easter_dates(data.events)
        self.trees = trees
        self.seed = seed

    def fit(self, sales: pd.DataFrame) -> Self:
        self.history_ = fill_gaps(sales)
        rows = lag_features(self.history_, sales.index[12:], self.easters)
        # `rows` lists the months of one category after another, as column order does.
        target = np.log(sales.iloc[12:]).to_numpy().ravel(order="F")
        target = target - rows["log_last_year"].to_numpy()
        known = ~np.isnan(target)
        self.model_ = HistGradientBoostingRegressor(
            max_iter=self.trees,
            learning_rate=0.05,
            max_leaf_nodes=4,
            min_samples_leaf=5,
            random_state=self.seed,
        ).fit(self._inputs(rows[known]), target[known])
        return self

    @staticmethod
    def _inputs(rows: pd.DataFrame) -> pd.DataFrame:
        return rows.drop(columns=["month", "category", "log_last_year"])

    def predict(self, months: pd.PeriodIndex) -> pd.DataFrame:
        rows = lag_features(self.history_, months, self.easters)
        if rows["log_last_year"].isna().any():
            raise ValueError("this model forecasts at most 12 months ahead")
        rows["sales"] = np.exp(rows["log_last_year"] + self.model_.predict(self._inputs(rows)))
        wide = rows.pivot_table(index="month", columns="category", values="sales")
        wide.columns.name = None
        return wide.reindex(index=months, columns=self.history_.columns)


class Average:
    """Equal-weight average. Models that err in different ways partly cancel out."""

    def __init__(self, members: list[Forecaster]) -> None:
        self.members = members

    def fit(self, sales: pd.DataFrame) -> Self:
        for member in self.members:
            member.fit(sales)
        return self

    def predict(self, months: pd.PeriodIndex) -> pd.DataFrame:
        total = sum(member.predict(months) for member in self.members)
        return total / len(self.members)  # type: ignore[return-value]


RIDGE_ALPHAS = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
BOOSTING_TREES = (10, 30, 100, 300)


def candidate_families(data: Dataset, seed: int = 42) -> dict[str, dict[str, ModelFactory]]:
    """Every usable model, as family -> setting -> factory. Settings are tuned by backtest."""

    def ridge(alpha: float) -> ModelFactory:
        return lambda: CalendarRidge(data, alpha)

    def frozen(alpha: float) -> ModelFactory:
        return lambda: CalendarRidge(data, alpha, "frozen")

    def boosting(trees: int) -> ModelFactory:
        return lambda: GrowthBoosting(data, trees, seed)

    return {
        "Same month last year": {"default": SeasonalNaive},
        "Last year plus growth": {"default": lambda: SeasonalNaive(growth=True)},
        "Last year plus average growth": {"default": AverageGrowth},
        "Holt-Winters": {"default": HoltWinters},
        "SARIMA": {"default": Sarima},
        "Calendar ridge": {f"alpha={a}": ridge(a) for a in RIDGE_ALPHAS},
        "Calendar ridge + drivers": {f"alpha={a}": frozen(a) for a in RIDGE_ALPHAS},
        "Gradient boosting": {f"trees={t}": boosting(t) for t in BOOSTING_TREES},
        "Average of three": {
            # Fixed in advance rather than picked by score: one smoothing model, one
            # ARIMA model and one regression.
            "default": lambda: Average([HoltWinters(), Sarima(), CalendarRidge(data, 1.0)])
        },
    }


BASELINE = "Same month last year"


def hindsight_family(data: Dataset) -> dict[str, ModelFactory]:
    """Not a candidate: it uses facts from the future to measure an upper limit."""

    def factory(alpha: float) -> ModelFactory:
        return lambda: CalendarRidge(data, alpha, "hindsight")

    return {f"alpha={a}": factory(a) for a in RIDGE_ALPHAS}
