"""Figures for the report. Each category keeps its colour in every chart."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from walmart_forecast.data import CATEGORIES

COLOURS = {"WomenClothing": "#257de0", "MenClothing": "#f47230", "OtherClothing": "#00b894"}
LABELS = {"WomenClothing": "Women", "MenClothing": "Men", "OtherClothing": "Other"}
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
STYLE: dict[Any, Any] = {
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlelocation": "left",
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "savefig.dpi": 160,
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _panels(title: str) -> tuple[Figure, list[Axes]]:
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True, layout="constrained")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
    for axis, category in zip(axes, CATEGORIES, strict=True):
        axis.set_title(f"{LABELS[category]}'s clothing" if category != "OtherClothing" else "Other")
        axis.set_ylabel("$ thousand")
        axis.yaxis.set_major_formatter("{x:,.0f}")
    return fig, list(axes)


def _dates(months: pd.Series | pd.Index) -> pd.DatetimeIndex:
    return pd.PeriodIndex(months).to_timestamp()


def forecast_figure(sales: pd.DataFrame, monthly: pd.DataFrame, coverage: float) -> Figure:
    year = pd.PeriodIndex(monthly["month"]).year[0]
    fig, axes = _panels(f"Sales history and {year} forecast")
    for axis, category in zip(axes, CATEGORIES, strict=True):
        rows = monthly[monthly["category"] == category]
        colour = COLOURS[category]
        axis.plot(_dates(sales.index), sales[category], color=MUTED, lw=1.5, label="Actual")
        axis.fill_between(
            _dates(rows["month"]),
            rows["low"],
            rows["high"],
            color=colour,
            alpha=0.2,
            lw=0,
            label=f"{coverage:.0%} range",
        )
        axis.plot(_dates(rows["month"]), rows["forecast"], color=colour, lw=2, label="Forecast")
        axis.set_ylim(0)
        axis.legend(loc="upper left", ncols=3, frameon=False, fontsize=9)
    return fig


def test_figure(test: pd.DataFrame, coverage: float) -> Figure:
    year = pd.PeriodIndex(test["month"]).year[0]
    fig, axes = _panels(f"{year} test: forecast made in December {year - 1} against real sales")
    for axis, category in zip(axes, CATEGORIES, strict=True):
        rows = test[test["category"] == category]
        x = range(12)
        colour = COLOURS[category]
        axis.fill_between(
            x,
            rows["low"],
            rows["high"],
            color=colour,
            alpha=0.2,
            lw=0,
            label=f"{coverage:.0%} range",
        )
        axis.plot(x, rows["forecast"], color=colour, lw=2, label="Forecast")
        axis.plot(x, rows["actual"], "o", color=INK, ms=5, label="Actual")
        axis.set_xticks(list(x), MONTHS)
        axis.set_ylim(0)
        axis.legend(loc="upper left", ncols=3, frameon=False, fontsize=9)
    return fig


def models_figure(results: dict[str, Any]) -> Figure:
    models = results["test"]["models"]
    hindsight = "Calendar ridge + drivers known in advance"
    mae = pd.Series({n: m["mae"] for n, m in models.items() if n != hindsight})
    mae = mae.sort_values(ascending=False)
    chosen = results["chosen"]["model"]
    fig, axis = plt.subplots(figsize=(9, 4), layout="constrained")
    colours = [COLOURS["WomenClothing"] if name == chosen else NEUTRAL for name in mae.index]
    bars = axis.barh(mae.index, mae, color=colours, height=0.6)
    axis.bar_label(bars, fmt="{:,.0f}", padding=4, color=INK)
    axis.set_title(
        f"Average error on {results['test']['year']} (blue: model chosen on earlier years)"
    )
    axis.set_xlabel("Mean absolute error, $ thousand per category and month")
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", labelcolor=INK, length=0)
    return fig


def seasonality_figure(results: dict[str, Any]) -> Figure:
    fig, axis = plt.subplots(figsize=(9, 4), layout="constrained")
    for category in CATEGORIES:
        index = results["analysis"]["seasonal_index"][category]
        axis.plot(
            range(12),
            list(index.values()),
            "o-",
            color=COLOURS[category],
            lw=2,
            ms=5,
            label=LABELS[category],
        )
    axis.set_xticks(range(12), MONTHS)
    axis.axhline(1, color=MUTED, lw=1)
    axis.set_title("Typical month compared with the year's average month (1.0)")
    axis.yaxis.set_major_formatter("{x:.1f}x")
    axis.legend(loc="upper left", ncols=3, frameon=False)
    return fig


def drivers_figure(results: dict[str, Any]) -> Figure:
    rows = pd.DataFrame(results["analysis"]["drivers"]).iloc[::-1]
    names = (
        rows["driver"].str.replace("_", " ").str.capitalize().str.replace("Real gdp", "Real GDP")
    )
    names = names.str.replace("Cpi", "Consumer prices")
    y = range(len(rows))
    fig, axis = plt.subplots(figsize=(9, 4), layout="constrained")
    axis.hlines(y, rows["level_correlation"], rows["change_correlation"], color=NEUTRAL, lw=2)
    axis.plot(rows["level_correlation"], y, "o", color=NEUTRAL, ms=9, label="Levels")
    axis.plot(
        rows["change_correlation"],
        y,
        "o",
        color=COLOURS["WomenClothing"],
        ms=9,
        label="Change on a year earlier",
    )
    axis.axvline(0, color=MUTED, lw=1)
    axis.set_yticks(list(y), names)
    axis.set_xlim(-1, 1)
    axis.set_xlabel("Correlation with sales")
    axis.set_title("Links with sales, before and after removing trend and seasons")
    axis.legend(loc="lower left", frameon=False)
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", labelcolor=INK, length=0)
    return fig


def save_all(
    sales: pd.DataFrame,
    results: dict[str, Any],
    test: pd.DataFrame,
    monthly: pd.DataFrame,
    folder: Path,
) -> None:
    coverage = results["forecast"]["coverage"]
    with plt.rc_context(STYLE):
        figures = {
            "forecast": forecast_figure(sales, monthly, coverage),
            "test_year": test_figure(test, coverage),
            "model_comparison": models_figure(results),
            "seasonality": seasonality_figure(results),
            "drivers": drivers_figure(results),
        }
        for name, figure in figures.items():
            # Without the version stamp, the same data always gives the same file.
            figure.savefig(folder / f"{name}.png", metadata={"Software": None})
            plt.close(figure)
