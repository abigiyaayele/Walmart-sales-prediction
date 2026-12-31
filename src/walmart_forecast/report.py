"""The findings report, written from the results so that text and numbers cannot drift."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

from walmart_forecast.models import BASELINE

NAMES = {"WomenClothing": "Women", "MenClothing": "Men", "OtherClothing": "Other"}


def _table(header: list[str], rows: Iterable[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _models(results: dict[str, Any]) -> str:
    selection, test = results["selection"]["models"], results["test"]["models"]
    chosen = results["chosen"]["model"]
    rows = []
    for name in sorted(selection, key=lambda n: selection[n]["mae"]):
        label = f"**{name}** (chosen)" if name == chosen else name
        rows.append(
            [
                label,
                selection[name]["setting"],
                f"{selection[name]['mae']:.0f}",
                f"{test[name]['mae']:.0f}",
                f"{test[name]['rmse']:.0f}",
                f"{test[name]['wape']:.1%}",
                f"{test[name]['bias']:+.1%}",
            ]
        )
    header = [
        "Model",
        "Setting",
        "Selection MAE",
        "Test MAE",
        "Test RMSE",
        "Test WAPE",
        "Test bias",
    ]
    return _table(header, rows)


def _quarters(results: dict[str, Any], quarterly: pd.DataFrame) -> str:
    def cell(forecast: float, low: float, high: float) -> str:
        return f"{forecast:,.0f} ({low:,.0f} to {high:,.0f})"

    rows = [
        [str(quarter), *map(cell, group["forecast"], group["low"], group["high"])]
        for quarter, group in quarterly.groupby("month")
    ]
    year = results["forecast"]["year"].values()
    rows.append(["Year", *(cell(v["forecast"], v["low"], v["high"]) for v in year)])
    return _table(["Quarter", *NAMES.values()], rows)


def _categories(test: dict[str, Any]) -> str:
    rows = []
    for category, own in test["by_category"].items():
        baseline = test["baseline_by_category"][category]["mae"]
        scores = [
            f"{own['mae']:.0f}",
            f"{baseline:.0f}",
            f"{own['wape']:.1%}",
            f"{own['bias']:+.1%}",
        ]
        rows.append([NAMES[category], *scores])
    return _table(["Category", "MAE", "Baseline MAE", "WAPE", "Bias"], rows)


def _growth(growth: dict[str, dict[str, float]]) -> str:
    years = list(growth["WomenClothing"])
    rows = [[year, *(f"{growth[category][year]:+.1%}" for category in NAMES)] for year in years]
    return _table(["Year", *NAMES.values()], rows)


def _easter(effects: list[dict[str, Any]]) -> str:
    rows = [
        [
            NAMES[effect["category"]],
            f"{effect['effect']:+.1%}",
            f"{effect['low']:+.1%} to {effect['high']:+.1%}",
            f"{effect['p_adjusted']:.3f}",
        ]
        for effect in effects
    ]
    return _table(["Category", "Effect", "95% interval", "Adjusted p"], rows)


def _drivers(links: list[dict[str, Any]]) -> str:
    rows = [
        [
            link["driver"].replace("_", " "),
            f"{link['level_correlation']:+.2f}",
            f"{link['change_correlation']:+.2f}",
            f"{link['p_adjusted']:.3f}",
        ]
        for link in links
    ]
    return _table(["Driver", "Levels", "Change on a year earlier", "Adjusted p (change)"], rows)


def _source(check: dict[str, Any]) -> str:
    rows = []
    for category, own in check.items():
        year = own.get("forecast_year")
        year_scores = (
            [
                f"{year['wape']:.1%}",
                f"{year['baseline_wape']:.1%}",
                f"{year['total_error']:+.1%}",
                f"{year['baseline_total_error']:+.1%}",
                f"{year['range_coverage']:.0%}",
            ]
            if year
            else ["n/a"] * 5
        )
        ratio = f"{own['ratio_low']:.2f} to {own['ratio_high']:.2f}"
        rows.append([NAMES[category], f"{own['correlation']:.4f}", ratio, *year_scores])
    header = ["Category", "Correlation", "Ratio to Census"]
    scores = ["2014 WAPE", "Baseline WAPE", "Year total", "Baseline year total", "Held by range"]
    return _table([*header, *scores], rows)


def render(results: dict[str, Any], quarterly: pd.DataFrame) -> str:
    found, test = results["analysis"], results["test"]
    chosen, year = results["chosen"]["model"], test["year"]
    distance = [[months, f"{wape:.1%}"] for months, wape in results["error_by_distance"].items()]
    gain = test["against_baseline"]
    verdict = (
        "The interval excludes zero."
        if gain["low"] > 0 or gain["high"] < 0
        else "The interval includes zero, so one test year cannot prove the difference."
    )
    return f"""# Findings

Written by `make pipeline`. Do not edit by hand. Money is in thousand dollars. MAE is the average \
error per category and month, and WAPE is that error as a share of sales.

## Model comparison

Models and settings were chosen on {results["selection"]["backtests"]} twelve-month backtests \
ending by December {year - 1}. Scores on {year} play no part in the choice.

{_models(results)}

"Calendar ridge + drivers known in advance" uses the real future economy and weather. Nobody has \
those in advance, so it could not be chosen. It shows what perfect knowledge of them would add.

{chosen} changes the {year} average error by {-gain["mae_reduction"]:+.0f} against \
"{BASELINE}" (95% interval {-gain["high"]:+.0f} to {-gain["low"]:+.0f}, resampling whole months). \
{verdict}

### By category, {year}

{_categories(test)}

### By distance, selection period

{_table(["Months ahead", "WAPE"], distance)}

## Ranges

The {test["range_target"]:.0%} range held {test["range_coverage"]:.0%} of the \
{test["models"][chosen]["n"]} real values in {year}. Over {test["range_rolling"]["origins"]} \
forecast dates, each using only errors known by then, it held \
{test["range_rolling"]["coverage"]:.0%}. The ranges are cautious on purpose, because three years \
of past errors are too few to justify tight ones.

## Forecast by quarter, with {results["forecast"]["coverage"]:.0%} ranges

{_quarters(results, quarterly)}

## Where the data comes from, and a real test on 2014

Each category compared with US Census sales of all clothing stores of that kind, 2009 to 2013. \
Census reports in million dollars, while the competition file says thousand. Where the ratio is \
almost constant, the two are the same series, and Census sales for 2014 can score the forecast. \
No model or setting was changed after seeing them.

{_source(results["source_check"])}

## Growth on the year before, using months known in both years

{_growth(found["yearly_growth"])}

## Easter timing

Change in a month's sales when all pre-Easter shopping falls in it.

{_easter(found["easter"])}

## Economy and weather

Correlation with sales. Shared trends inflate the first column. These are associations, not causes.

{_drivers(found["drivers"])}
"""
