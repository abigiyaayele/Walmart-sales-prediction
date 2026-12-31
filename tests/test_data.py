import numpy as np
import pandas as pd
import pytest

from walmart_forecast.data import (
    CATEGORIES,
    DataError,
    _weather_number,
    load_events,
    load_macro,
    load_sales,
    outliers,
)


def write_sales(path, change=None):
    rows = pd.DataFrame(
        [(2009, m, c, 100.0 + m) for m in range(1, 13) for c in CATEGORIES],
        columns=["Year", "Month", "ProductCategory", "Sales(In ThousandDollars)"],
    )
    rows = rows if change is None else change(rows)
    rows.to_csv(path, index=False)
    return path


def test_sales_cover_every_month_and_keep_their_gaps(data):
    assert data.sales.shape == (60, 3)
    assert list(data.sales.columns) == CATEGORIES
    assert data.sales.isna().sum().sum() == 10
    assert data.sales.loc["2009-01", "WomenClothing"] == 1755
    assert np.isnan(data.sales.loc["2010-04", "WomenClothing"])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r.drop(columns="Month"), "missing columns"),
        (lambda r: r.assign(ProductCategory="Shoes"), "unknown categories"),
        (lambda r: pd.concat([r, r.iloc[:1]]), "more than one row"),
        (lambda r: r.assign(Month=13), "between 1 and 12"),
        (lambda r: r[r["Month"] != 5], "months are missing"),
        (lambda r: r.replace({"Sales(In ThousandDollars)": {101.0: -5.0}}), "positive"),
        (lambda r: r.replace({"Sales(In ThousandDollars)": {101.0: "n/a?"}}), "contain text"),
    ],
)
def test_bad_sales_files_are_refused(tmp_path, change, message):
    with pytest.raises(DataError, match=message):
        load_sales(write_sales(tmp_path / "train.csv", change))


def test_row_order_does_not_matter(tmp_path):
    ordered = load_sales(write_sales(tmp_path / "a.csv"))
    path = write_sales(tmp_path / "b.csv", lambda rows: rows.sample(frac=1, random_state=1))
    shuffled = load_sales(path)
    pd.testing.assert_frame_equal(ordered, shuffled)


def test_event_days_are_recovered_from_the_stored_year(data):
    """Regression: Excel stored 19 January as January 2019 and 31 October as October 1931."""
    events = data.events.set_index(["event", data.events["date"].dt.year])["date"]
    assert events["Martin Luther King Jr. Day", 2009] == pd.Timestamp("2009-01-19")
    assert events["Halloween", 2012] == pd.Timestamp("2012-10-31")
    assert events["Easter Sunday", 2013] == pd.Timestamp("2013-03-31")
    thanksgiving = data.events.loc[data.events["event"] == "Thanksgiving Day", "date"]
    assert len(thanksgiving) == 8
    assert (thanksgiving.dt.dayofweek == 3).all()
    assert thanksgiving.dt.day.between(22, 28).all()


def test_an_impossible_event_date_is_refused(tmp_path):
    path = tmp_path / "events.xlsx"
    pd.DataFrame(
        {
            "Year": [2009],
            "MonthDate": [pd.Timestamp("2031-02-01")],
            "Event": ["x"],
            "DayCategory": ["Event"],
        }
    ).to_excel(path, index=False)
    with pytest.raises(DataError, match="no valid date"):
        load_events(path)


def test_weather_year_comes_from_the_sheet_name(data):
    """Regression: the Year column says 2009 on every sheet."""
    assert str(data.weather.index[0]) == "2009-01"
    assert str(data.weather.index[-1]) == "2016-12"
    assert data.weather.index.is_unique
    assert data.weather.loc["2010-07", "temperature"] > data.weather.loc["2010-01", "temperature"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (5, 5.0),
        ("T", 0.0),
        ("- 3", -3.0),
        ("\N{MINUS SIGN}3", -3.0),
        ("1.27", 1.27),
    ],
)
def test_weather_values(raw, expected):
    assert _weather_number(raw) == expected


def test_unrecorded_weather_is_missing_not_zero():
    assert np.isnan(_weather_number("-"))


def test_macro_columns_are_required(tmp_path):
    path = tmp_path / "macro.xlsx"
    pd.DataFrame({"Year-Month": ["2009 - Jan"], "CPI": [233.4]}).to_excel(path, index=False)
    with pytest.raises(DataError, match="missing columns"):
        load_macro(path)


def test_an_unusual_month_is_reported(data):
    changed = data.sales.copy()
    changed.loc["2012-05", "MenClothing"] *= 3
    found = outliers(changed)
    assert outliers(data.sales).empty
    assert "2012-05" in set(found.loc[found["category"] == "MenClothing", "month"].astype(str))
