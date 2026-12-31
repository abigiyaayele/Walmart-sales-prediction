"""The full run: check, analyse, choose, test, refit on all data and forecast."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from walmart_forecast import analysis, plots, report, source_check
from walmart_forecast.config import Config
from walmart_forecast.data import CATEGORIES, SALES_COLUMN, Dataset, load_dataset, outliers
from walmart_forecast.evaluation import backtest, compare_with_baseline, score, selection_origins
from walmart_forecast.intervals import ErrorHistory, by_period, coverage_of, rolling_coverage
from walmart_forecast.models import (
    BASELINE,
    Forecaster,
    ModelFactory,
    candidate_families,
    hindsight_family,
)

log = logging.getLogger(__name__)
MODEL_FILE = "model.joblib"
HINDSIGHT = "Calendar ridge + drivers known in advance"


@dataclass(frozen=True)
class TrainedForecast:
    """Everything needed to forecast again without the raw data."""

    model_name: str
    setting: str
    model: Forecaster
    trained_until: pd.Period
    max_horizon: int
    errors: dict[str, ErrorHistory]  # by frequency: "M", "Q", "Y"

    def predict(self, months: int, coverage: float) -> pd.DataFrame:
        """Monthly forecast in thousand dollars with a likely range."""
        if not 1 <= months <= self.max_horizon:
            raise ValueError(f"months must be between 1 and {self.max_horizon}, got {months}")
        index = pd.period_range(self.trained_until + 1, periods=months, freq="M", name="month")
        rows = self.model.predict(index).rename_axis("month").reset_index()
        rows = rows.melt("month", var_name="category", value_name="forecast")
        return self.errors["M"].add_range(rows, coverage)

    def totals(self, monthly: pd.DataFrame, frequency: str, coverage: float) -> pd.DataFrame:
        """Quarter ("Q") or year ("Y") totals. Ranges come from errors on totals.

        Adding up monthly lows and highs would give ranges that are too wide, because
        high and low months partly cancel out.
        """
        periods = pd.PeriodIndex(monthly["month"]).asfreq(frequency)
        rows = monthly.assign(month=periods).groupby(["month", "category"], sort=False)["forecast"]
        return self.errors[frequency].add_range(rows.sum().reset_index(), coverage)


def save_model(trained: TrainedForecast, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(trained, path)


def load_model(path: Path) -> TrainedForecast:
    """Load a saved model. Only open files you created: joblib files can run code."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `make pipeline` first.")
    trained = joblib.load(path)
    if not isinstance(trained, TrainedForecast):
        raise TypeError(f"{path} does not contain a trained forecast")
    return trained


def _run_backtests(
    factories: dict[tuple[str, str], ModelFactory],
    data: Dataset,
    origins: pd.PeriodIndex,
    horizon: int,
) -> dict[tuple[str, str], pd.DataFrame]:
    names = list(factories)
    runs = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(backtest)(factories[name], data.sales, origins, horizon) for name in names
    )
    return dict(zip(names, runs, strict=True))


def compare_models(data: Dataset, config: Config) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Tune and choose on the selection period, then score everything once on the test year."""
    sales = data.sales
    origins = selection_origins(
        sales, config.min_train_months, config.horizon, config.selection_end
    )
    families = candidate_families(data, config.seed)
    factories = {(f, s): make for f, settings in families.items() for s, make in settings.items()}
    factories |= {(HINDSIGHT, s): make for s, make in hindsight_family(data).items()}

    selection = _run_backtests(factories, data, origins, config.horizon)
    mae = {name: score(rows)["mae"] for name, rows in selection.items()}
    tuned = {
        family: min((name for name in mae if name[0] == family), key=mae.__getitem__)
        for family in [*families, HINDSIGHT]
    }
    chosen = min(families, key=lambda family: mae[tuned[family]])
    log.info("chosen on data up to %s: %s", config.selection_end, chosen)

    test_origin = pd.period_range(f"{config.test_year - 1}-12", periods=1, freq="M")
    test = _run_backtests(
        {tuned[family]: factories[tuned[family]] for family in tuned},
        data,
        test_origin,
        config.horizon,
    )

    all_origins = selection_origins(sales, config.min_train_months, config.horizon, sales.index[-1])
    every_backtest = backtest(factories[tuned[chosen]], sales, all_origins, config.horizon)
    errors = ErrorHistory.from_backtest(selection[tuned[chosen]])
    chosen_test = errors.add_range(test[tuned[chosen]], config.coverage)
    chosen_selection = selection[tuned[chosen]]
    results = {
        "selection": {
            "origins": [str(origins[0]), str(origins[-1])],
            "backtests": len(origins),
            "models": {f: {"setting": tuned[f][1], **score(selection[tuned[f]])} for f in tuned},
        },
        "chosen": {"model": chosen, "setting": tuned[chosen][1]},
        "test": {
            "year": config.test_year,
            "models": {f: score(test[tuned[f]]) for f in tuned},
            "by_category": {
                c: score(chosen_test[chosen_test["category"] == c]) for c in CATEGORIES
            },
            "baseline_by_category": {
                c: score(test[tuned[BASELINE]].query("category == @c")) for c in CATEGORIES
            },
            "by_quarter": score(by_period(test[tuned[chosen]], "Q")),
            "baseline_by_quarter": score(by_period(test[tuned[BASELINE]], "Q")),
            "against_baseline": compare_with_baseline(
                chosen_test, test[tuned[BASELINE]], config.seed
            ),
            "range_target": config.coverage,
            "range_coverage": coverage_of(chosen_test),
            "range_rolling": rolling_coverage(every_backtest, config.coverage),
        },
        "error_by_distance": {
            f"{start}-{start + 2}": score(
                chosen_selection[chosen_selection["step"].between(start, start + 2)]
            )["wape"]
            for start in range(1, config.horizon, 3)
        },
    }
    return results, {"test": chosen_test}


def train_final(data: Dataset, config: Config, family: str, setting: str) -> TrainedForecast:
    """Refit the chosen model on every month and keep its backtest errors for the ranges."""
    factory = candidate_families(data, config.seed)[family][setting]
    origins = selection_origins(
        data.sales, config.min_train_months, config.horizon, data.sales.index[-1]
    )
    past = backtest(factory, data.sales, origins, config.horizon)
    years = past.dropna(subset=["actual"])["month"].nunique() / 12
    # Only origins at a quarter's end forecast whole quarters.
    quarter_ends = past[past["origin"].map(lambda origin: origin.month % 3 == 0)]
    # Any twelve months count as a year here, or there would be one error per year.
    twelve_months = (
        past.dropna(subset=["actual"])
        .groupby(["origin", "category"])[["forecast", "actual"]]
        .sum()
        .reset_index()
    )
    errors = {"M": past, "Q": by_period(quarter_ends, "Q"), "Y": twelve_months}
    return TrainedForecast(
        model_name=family,
        setting=setting,
        model=factory().fit(data.sales),
        trained_until=data.sales.index[-1],
        max_horizon=config.horizon,
        errors={
            frequency: ErrorHistory.from_backtest(rows, years) for frequency, rows in errors.items()
        },
    )


def kaggle_submission(monthly: pd.DataFrame) -> pd.DataFrame:
    """The competition's odd format: rows 1 to 36 in month and category order, headed 'Year'."""
    order = monthly.assign(rank=monthly["category"].map(CATEGORIES.index))
    order = order.sort_values(["month", "rank"])
    return pd.DataFrame(
        {"Year": range(1, len(order) + 1), SALES_COLUMN: order["forecast"].round(1).to_numpy()}
    )


def analyse(data: Dataset) -> dict[str, Any]:
    index = analysis.seasonal_index(data.sales)
    growth = analysis.yearly_growth(data.sales)
    return {
        "months": len(data.sales),
        "missing_sales": int(data.sales.isna().sum().sum()),
        "outliers": len(outliers(data.sales)),
        "seasonal_index": {
            c: dict(zip(index.index.astype(str), index[c], strict=True)) for c in index
        },
        "yearly_growth": {
            c: dict(zip(growth.index.astype(str), growth[c], strict=True)) for c in growth
        },
        "easter": analysis.easter_effect(data).to_dict("records"),
        "drivers": analysis.driver_links(data).to_dict("records"),
    }


def _write_csv(rows: pd.DataFrame, path: Path) -> None:
    rows.to_csv(path, index=False, float_format="%.1f")


def _rounded(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    return round(value, 4) if isinstance(value, float) else value


def run(config: Config) -> dict[str, Any]:
    """Run every step and write the processed data, model, forecasts, figures and report."""
    data = load_dataset(config.raw)
    config.processed.mkdir(parents=True, exist_ok=True)
    data.sales.to_csv(config.processed / "sales.csv")
    data.macro.join(data.weather).to_csv(config.processed / "drivers.csv")
    data.events.to_csv(config.processed / "events.csv", index=False)

    results: dict[str, Any] = {"analysis": analyse(data)}
    comparison, frames = compare_models(data, config)
    results |= comparison

    trained = train_final(
        data, config, comparison["chosen"]["model"], comparison["chosen"]["setting"]
    )
    model_path = config.artifacts / MODEL_FILE
    save_model(trained, model_path)

    # Forecast from the reloaded file, so a broken artifact fails the run.
    trained = load_model(model_path)
    monthly = trained.predict(config.horizon, config.coverage)
    quarterly = trained.totals(monthly, "Q", config.coverage)
    yearly = trained.totals(monthly, "Y", config.coverage)
    results["forecast"] = {
        "coverage": config.coverage,
        "year": {
            row.category: {"forecast": row.forecast, "low": row.low, "high": row.high}
            for row in yearly.itertuples()
        },
    }

    # Runs last on purpose: nothing above may depend on real sales from the forecast year.
    census = config.external / "census_clothing_stores.csv"
    results["source_check"] = source_check.check(data.sales, monthly, census)

    results = _rounded(results)
    reports = config.reports
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    _write_csv(monthly, reports / "forecast_monthly.csv")
    _write_csv(quarterly, reports / "forecast_quarterly.csv")
    kaggle_submission(monthly).to_csv(reports / "kaggle_submission.csv", index=False)
    _write_csv(frames["test"], reports / "test_predictions.csv")
    (reports / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (reports / "findings.md").write_text(report.render(results, quarterly))
    plots.save_all(data.sales, results, frames["test"], monthly, reports / "figures")
    log.info("reports written to %s", reports)
    return results
