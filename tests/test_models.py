import numpy as np
import pandas as pd
import pytest

from walmart_forecast.models import (
    AverageGrowth,
    CalendarRidge,
    SeasonalNaive,
    candidate_families,
    future_months,
)

FAMILIES = [
    "Same month last year",
    "Last year plus growth",
    "Last year plus average growth",
    "Holt-Winters",
    "SARIMA",
    "Calendar ridge",
    "Calendar ridge + drivers",
    "Gradient boosting",
    "Average of three",
]


def first_setting(data, family):
    return next(iter(candidate_families(data)[family].values()))


def test_every_family_is_tested(data):
    assert list(candidate_families(data)) == FAMILIES


@pytest.mark.parametrize("family", FAMILIES)
def test_forecast_is_complete_and_plausible(data, family):
    train = data.sales.loc[:"2012-12"]
    months = future_months(train, 12)
    forecast = first_setting(data, family)().fit(train).predict(months)
    assert forecast.index.equals(months)
    assert list(forecast.columns) == list(train.columns)
    assert forecast.notna().all().all()
    last_year = train.iloc[-12:].mean()
    assert forecast.mean().between(0.7 * last_year, 1.4 * last_year).all()


@pytest.mark.parametrize("family", FAMILIES)
def test_forecast_ignores_everything_after_the_training_window(data, family):
    """The main leakage guard: later sales, economy and weather must not change a forecast."""
    train = data.sales.loc[:"2011-12"]
    months = future_months(train, 12)
    changed = type(data)(
        sales=data.sales.mul(np.where(data.sales.index > train.index[-1], 50, 1), axis=0),
        macro=data.macro.mul(np.where(data.macro.index > train.index[-1], 50, 1), axis=0),
        weather=data.weather.add(np.where(data.weather.index > train.index[-1], 50, 0), axis=0),
        events=data.events,
    )
    before = first_setting(data, family)().fit(train).predict(months)
    after = first_setting(changed, family)().fit(changed.sales.loc[:"2011-12"]).predict(months)
    pd.testing.assert_frame_equal(before, after)


def test_hindsight_does_use_the_future(data):
    train = data.sales.loc[:"2011-12"]
    months = future_months(train, 12)
    frozen = CalendarRidge(data, 1.0, "frozen").fit(train).predict(months)
    hindsight = CalendarRidge(data, 1.0, "hindsight").fit(train).predict(months)
    assert not np.allclose(frozen, hindsight)


def test_seasonal_naive_repeats_last_year(data):
    train = data.sales.loc[:"2011-12"]
    forecast = SeasonalNaive().fit(train).predict(future_months(train, 12))
    assert forecast.loc["2012-12", "WomenClothing"] == 4775


def test_average_growth_recovers_a_constant_rate():
    months = pd.period_range("2009-01", periods=36, freq="M")
    sales = pd.DataFrame({"a": 100 * 1.1 ** (np.arange(36) // 12)}, months)
    forecast = AverageGrowth().fit(sales).predict(future_months(sales, 12))
    assert forecast["a"].to_numpy() == pytest.approx(133.1)


@pytest.mark.parametrize(
    "family",
    [
        "Same month last year",
        "Last year plus growth",
        "Last year plus average growth",
        "Gradient boosting",
    ],
)
def test_models_built_on_last_year_refuse_a_longer_horizon(data, family):
    model = first_setting(data, family)().fit(data.sales)
    with pytest.raises(ValueError, match="at most 12 months"):
        model.predict(future_months(data.sales, 13))
