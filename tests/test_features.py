import numpy as np
import pandas as pd
import pytest

from walmart_forecast.features import (
    calendar_features,
    easter_dates,
    easter_share,
    fill_gaps,
    lag_features,
    weekend_days,
)


def test_easter_share_splits_between_march_and_april(data):
    easters = easter_dates(data.events)
    share = pd.Series(
        easter_share(pd.period_range("2009-01", "2013-12", freq="M"), easters),
        pd.period_range("2009-01", "2013-12", freq="M"),
    )
    assert share["2013-03"] == 1  # Easter on 31 March
    assert share["2011-04"] == 1  # Easter on 24 April
    assert share["2010-04"] == pytest.approx(3 / 14)  # Easter on 4 April
    assert share.groupby(share.index.year).sum().to_numpy() == pytest.approx(1)


def test_easter_share_needs_a_date_for_each_year(data):
    with pytest.raises(ValueError, match="2020"):
        easter_share(pd.period_range("2020-01", "2020-12", freq="M"), easter_dates(data.events))


def test_weekend_days():
    # February 2009 had exactly four of each weekday; August 2009 had five of each weekend day.
    assert list(weekend_days(pd.PeriodIndex(["2009-02", "2009-08"], freq="M"))) == [8, 10]


def test_calendar_features_have_one_month_flag_per_row(data):
    months = pd.period_range("2012-11", "2013-02", freq="M")
    features = calendar_features(months, easter_dates(data.events), pd.Period("2012-12", "M"))
    assert (features.filter(like="month_").sum(axis=1) == 1).all()
    assert features["trend"].tolist() == pytest.approx([-1 / 12, 0, 1 / 12, 2 / 12])


def test_fill_gaps_restores_a_steady_pattern_and_leaves_known_values():
    months = pd.period_range("2009-01", periods=48, freq="M")
    position = np.arange(48)
    sales = pd.DataFrame({"a": np.exp(6 + 0.005 * position + 0.3 * (months.month == 12))}, months)
    holed = sales.copy()
    holed.iloc[[5, 23]] = np.nan
    pd.testing.assert_frame_equal(fill_gaps(holed), sales)


def test_lag_features_only_use_the_year_before(data):
    target = pd.period_range("2012-01", "2012-12", freq="M")
    easters = easter_dates(data.events)
    known = fill_gaps(data.sales.loc[:"2011-12"])
    changed = pd.concat([known, data.sales.loc["2012-01":] * 100])
    pd.testing.assert_frame_equal(
        lag_features(known, target, easters), lag_features(changed, target, easters)
    )
