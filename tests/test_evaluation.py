import numpy as np
import pandas as pd
import pytest

from walmart_forecast.evaluation import backtest, compare_with_baseline, score, selection_origins
from walmart_forecast.intervals import ErrorHistory, by_period, coverage_of, rolling_coverage
from walmart_forecast.models import SeasonalNaive


def rows(forecast, actual, origin="2012-12"):
    months = pd.period_range(pd.Period(origin, "M") + 1, periods=len(actual), freq="M")
    return pd.DataFrame(
        {
            "origin": pd.Period(origin, "M"),
            "month": months,
            "category": "a",
            "forecast": np.asarray(forecast, float),
            "actual": np.asarray(actual, float),
        }
    )


def test_score():
    result = score(rows([110, 80, 500], [100, 100, np.nan]))
    assert result["n"] == 2  # a month without a real value is not scored
    assert result["mae"] == 15
    assert result["rmse"] == pytest.approx(np.sqrt(250))
    assert result["wape"] == pytest.approx(0.15)
    assert result["bias"] == pytest.approx(-0.05)


def test_selection_never_reaches_the_test_year(data, config):
    origins = selection_origins(data.sales, 24, 12, config.selection_end)
    result = backtest(SeasonalNaive, data.sales, origins, 12)
    assert (origins[0], origins[-1]) == (pd.Period("2010-12"), pd.Period("2011-12"))
    assert result["month"].max() == config.selection_end
    assert (result["month"] > result["origin"]).all()
    assert result["step"].min() == 1
    assert result["step"].max() == 12


def test_selection_needs_enough_history(data):
    with pytest.raises(ValueError, match="not enough history"):
        selection_origins(data.sales, 24, 12, pd.Period("2011-06", "M"))


def test_backtest_pairs_each_forecast_with_its_own_real_value(data):
    origin = pd.period_range("2012-12", periods=1, freq="M")
    result = backtest(SeasonalNaive, data.sales, origin, 12).set_index(["month", "category"])
    row = result.loc[(pd.Period("2013-12", "M"), "MenClothing")]
    assert (row["forecast"], row["actual"]) == (1080, 1085)


def test_comparison_finds_a_clear_gain_and_no_gain():
    actual = np.full(12, 100.0)
    good, bad = rows(actual + 1, actual), rows(actual + 10, actual)
    better = compare_with_baseline(good, bad, seed=1, draws=500)
    assert better["mae_reduction"] == 9
    assert better["low"] > 0
    same = compare_with_baseline(good, good, seed=1, draws=500)
    assert same["mae_reduction"] == same["low"] == same["high"] == 0


def test_range_widens_with_coverage_and_with_fewer_independent_errors():
    sizes = np.linspace(0, 0.2, 200)
    few, many = ErrorHistory(sizes, 9), ErrorHistory(sizes, 1000)
    assert few.width(0.5) < few.width(0.8) < few.width(0.9)
    assert few.width(0.8) > many.width(0.8)


def test_range_is_proportional_and_contains_the_forecast():
    history = ErrorHistory.from_backtest(rows([100] * 12, [90, 110] * 6))
    ranged = history.add_range(pd.DataFrame({"forecast": [100.0, 1000.0]}), 0.8)
    assert (ranged["low"] < ranged["forecast"]).all()
    assert (ranged["high"] > ranged["forecast"]).all()
    assert ranged["high"].iloc[1] == pytest.approx(10 * ranged["high"].iloc[0])


@pytest.mark.parametrize("coverage", [0, 0.95, 1.2])
def test_unsupported_coverage_is_refused(coverage):
    with pytest.raises(ValueError, match="coverage"):
        ErrorHistory(np.array([0.1]), 9).width(coverage)


def test_errors_are_required():
    with pytest.raises(ValueError, match="at least one past error"):
        ErrorHistory.from_backtest(rows([1.0], [np.nan]))


def test_coverage_counts_only_known_values():
    ranged = rows([100] * 3, [100, 200, np.nan]).assign(low=90, high=110)
    assert coverage_of(ranged) == 0.5


def test_quarter_totals_leave_out_months_without_a_real_value():
    result = by_period(rows([10, 20, 30], [11, np.nan, 33]), "Q").iloc[0]
    assert (result["forecast"], result["actual"]) == (40, 44)


def test_rolling_coverage_uses_only_errors_known_at_each_origin(data):
    origins = pd.period_range("2010-12", "2012-12", freq="M")
    result = backtest(SeasonalNaive, data.sales, origins, 12)
    before = rolling_coverage(result, 0.8)
    assert before["origins"] == 13
    # Errors from 2013 are unknown at every origin, so huge ones must not widen any range.
    late = result.assign(
        actual=result["actual"].where(result["month"] <= pd.Period("2012-12"), 1e6)
    )
    assert rolling_coverage(late, 0.8)["coverage"] < before["coverage"]
