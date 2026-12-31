"""End to end on the real data: the same steps as `make pipeline`, in a temporary folder."""

import dataclasses
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from walmart_forecast import analysis, cli, pipeline
from walmart_forecast.config import load_config


@pytest.fixture(scope="module")
def finished(config, tmp_path_factory):
    folder = tmp_path_factory.mktemp("run")
    local = dataclasses.replace(
        config,
        processed=folder / "processed",
        artifacts=folder / "artifacts",
        reports=folder / "reports",
    )
    return local, pipeline.run(local)


def test_all_outputs_are_written(finished):
    local, results = finished
    names = {path.name for path in local.reports.rglob("*.*")}
    assert {
        "results.json",
        "findings.md",
        "forecast_monthly.csv",
        "forecast_quarterly.csv",
        "kaggle_submission.csv",
        "test_predictions.csv",
        "forecast.png",
    } <= names
    assert json.loads((local.reports / "results.json").read_text()) == results


def test_the_chosen_model_won_the_selection_and_beats_the_baseline(finished):
    _, results = finished
    chosen = results["chosen"]["model"]
    selection = {k: v["mae"] for k, v in results["selection"]["models"].items()}
    selection.pop(pipeline.HINDSIGHT)
    assert min(selection, key=selection.get) == chosen
    test = results["test"]["models"]
    assert test[chosen]["mae"] < test["Same month last year"]["mae"]
    assert test[chosen]["n"] == 35  # 36 values, one missing


def test_forecast_table(finished):
    local, _ = finished
    monthly = pd.read_csv(local.reports / "forecast_monthly.csv")
    assert monthly["month"].nunique() == 12
    assert (monthly["month"].min(), monthly["month"].max()) == ("2014-01", "2014-12")
    assert (monthly["low"] < monthly["forecast"]).all()
    assert (monthly["forecast"] < monthly["high"]).all()
    busiest = monthly.loc[monthly.groupby("category")["forecast"].idxmax(), "month"]
    assert (busiest == "2014-12").all()


def test_quarters_add_up_and_have_narrower_ranges_than_summed_months(finished):
    local, _ = finished
    monthly = pd.read_csv(local.reports / "forecast_monthly.csv")
    quarterly = pd.read_csv(local.reports / "forecast_quarterly.csv")
    assert quarterly["forecast"].sum() == pytest.approx(monthly["forecast"].sum(), abs=2)
    width = (quarterly["high"] - quarterly["low"]).sum()
    assert width < (monthly["high"] - monthly["low"]).sum()


def test_kaggle_rows_follow_month_then_women_men_other(finished):
    local, _ = finished
    submission = pd.read_csv(local.reports / "kaggle_submission.csv")
    monthly = pd.read_csv(local.reports / "forecast_monthly.csv").set_index(["month", "category"])
    template = pd.read_csv(local.raw / "Kaggle_Submission_Format.csv")
    assert list(submission.columns) == list(template.columns)
    assert submission["Year"].tolist() == template["Year"].tolist()
    values = submission.iloc[:, 1]
    assert values[0] == monthly.loc[("2014-01", "WomenClothing"), "forecast"]
    assert values[1] == monthly.loc[("2014-01", "MenClothing"), "forecast"]
    assert values[35] == monthly.loc[("2014-12", "OtherClothing"), "forecast"]


def test_saved_model_reloads_and_validates_its_input(finished):
    local, _ = finished
    trained = pipeline.load_model(local.artifacts / pipeline.MODEL_FILE)
    first, second = trained.predict(3, 0.8), trained.predict(3, 0.8)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 9
    for months in (0, 13):
        with pytest.raises(ValueError, match="months must be between"):
            trained.predict(months, 0.8)


def test_a_file_that_is_not_a_model_is_refused(tmp_path):
    joblib.dump({"not": "a model"}, tmp_path / "model.joblib")
    with pytest.raises(TypeError):
        pipeline.load_model(tmp_path / "model.joblib")


def config_file(local, folder):
    folder.mkdir()
    text = "\n".join(
        [
            "[paths]",
            *(
                f'{n} = "{getattr(local, n)}"'
                for n in ("raw", "external", "processed", "artifacts", "reports")
            ),
            "[backtest]",
            "horizon = 12",
            "min_train_months = 24",
            'selection_end = "2012-12"',
            "test_year = 2013",
            "[intervals]",
            "coverage = 0.8",
            "[model]",
            "seed = 42",
        ]
    )
    path = folder / "test.toml"
    path.write_text(text)
    return path


def test_command_line_forecast(finished, tmp_path, capsys):
    path = config_file(finished[0], tmp_path / "configs")
    assert cli.main(["--config", str(path), "check"]) == 0
    assert cli.main(["--config", str(path), "forecast", "--months", "2"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0] == "month,category,forecast,low,high"
    assert len(lines) == 7
    assert cli.main(["--config", str(path), "forecast", "--months", "24"]) == 1


def test_command_line_explains_a_missing_model(finished, tmp_path, caplog):
    local = dataclasses.replace(finished[0], artifacts=tmp_path / "nothing")
    path = config_file(local, tmp_path / "configs")
    assert cli.main(["--config", str(path), "forecast"]) == 1
    assert "make pipeline" in caplog.text


def test_settings_that_would_leak_are_refused(tmp_path, config):
    with pytest.raises(ValueError, match="before the test year"):
        dataclasses.replace(config, selection_end=pd.Period("2013-06", "M"))
    path = config_file(config, tmp_path / "configs")
    assert load_config(path) == config


def test_growth_compares_only_months_known_in_both_years():
    months = pd.period_range("2009-01", periods=24, freq="M")
    sales = pd.DataFrame({"a": [100.0] * 12 + [110.0] * 12}, months)
    sales.iloc[3] = np.nan  # one missing month must not look like growth
    assert analysis.yearly_growth(sales).loc[2010, "a"] == pytest.approx(0.1)


def test_seasonal_index_averages_to_one(data):
    index = analysis.seasonal_index(data.sales)
    assert index.mean().to_numpy() == pytest.approx(1)
    assert (index.idxmax() == 12).all()
