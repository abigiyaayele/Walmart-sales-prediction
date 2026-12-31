import numpy as np
import pandas as pd
import pytest

from walmart_forecast.data import DataError
from walmart_forecast.source_check import compare, load_census, score_forecast


@pytest.fixture
def census(config):
    return load_census(config.external / "census_clothing_stores.csv")


def test_mens_and_other_follow_the_census_but_womens_does_not(data, census):
    table = compare(data.sales, census)
    assert table["same_series"].to_dict() == {
        "WomenClothing": False,
        "MenClothing": True,
        "OtherClothing": True,
    }
    assert table.loc[["MenClothing", "OtherClothing"], "correlation"].min() > 0.998


def test_a_perfect_forecast_scores_zero_whatever_the_scale():
    months = pd.period_range("2013-01", "2014-12", freq="M", name="month")
    census = pd.DataFrame({"a": np.arange(100.0, 124.0)}, months)
    sales = census.loc[:"2013-12"] * 1.05
    forecast = census.loc["2014-01":, "a"].to_numpy() * 1.05
    monthly = pd.DataFrame({"month": months[12:], "category": "a", "forecast": forecast})
    monthly = monthly.assign(low=forecast * 0.9, high=forecast * 1.1)
    result = score_forecast(monthly, sales, census, "a")
    assert result["wape"] == pytest.approx(0)
    assert result["total_error"] == pytest.approx(0)
    assert result["baseline_wape"] > 0.05
    assert result["range_coverage"] == 1


def test_an_incomplete_census_file_is_refused(tmp_path):
    path = tmp_path / "census.csv"
    path.write_text("month,MRTSSM44811USN\n2009-01,510\n")
    with pytest.raises(DataError, match="missing columns"):
        load_census(path)
