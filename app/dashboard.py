"""Planning dashboard: `make dashboard`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from walmart_forecast.config import load_config
from walmart_forecast.data import CATEGORIES, load_sales
from walmart_forecast.pipeline import HINDSIGHT, MODEL_FILE, TrainedForecast, load_model
from walmart_forecast.plots import COLOURS, LABELS, MONTHS

CONFIG = load_config(Path(__file__).parents[1] / "configs" / "default.toml")
INK, MUTED = "#191919", "#666666"
BY_MONTH = alt.X("month:T", title=None)
DOLLARS = alt.Y("sales:Q", title="$ thousand")


@st.cache_resource
def trained_model(modified: float) -> TrainedForecast:
    """`modified` is part of the cache key, so a new pipeline run is picked up."""
    return load_model(CONFIG.artifacts / MODEL_FILE)


@st.cache_data
def sales_history() -> pd.DataFrame:
    return load_sales(CONFIG.raw / "train.csv")


def money(thousands: float) -> str:
    return f"${thousands / 1000:,.1f}M"


def plan(model: TrainedForecast, category: str, coverage: float) -> None:
    monthly = model.predict(model.max_horizon, coverage)
    quarterly = model.totals(monthly, "Q", coverage)
    yearly = model.totals(monthly, "Y", coverage)
    year = pd.PeriodIndex(monthly["month"]).year[0]
    own = monthly[monthly["category"] == category]
    total = yearly[yearly["category"] == category].iloc[0]
    peak = own.loc[own["forecast"].idxmax()]
    average = own["forecast"].mean()

    first, second, third = st.columns(3)
    first.metric(f"{year} sales", money(total["forecast"]))
    second.metric("Likely range", f"{money(total['low'])} to {money(total['high'])}")
    third.metric(
        "Busiest month",
        MONTHS[peak["month"].month - 1],
        f"{peak['forecast'] / average:.1f} times an average month",
        delta_color="off",
        delta_arrow="off",
    )

    past = sales_history()[category].rename("sales").rename_axis("month").reset_index()
    past["month"] = pd.PeriodIndex(past["month"]).to_timestamp()
    future = own.rename(columns={"forecast": "sales"})
    future["month"] = pd.PeriodIndex(future["month"]).to_timestamp()
    tooltip = [alt.Tooltip("month:T", format="%B %Y"), alt.Tooltip("sales:Q", format=",.0f")]
    limits = [alt.Tooltip("low:Q", format=",.0f"), alt.Tooltip("high:Q", format=",.0f")]
    colour = COLOURS[category]
    st.altair_chart(
        alt.layer(
            alt.Chart(future)
            .mark_area(color=colour, opacity=0.2)
            .encode(BY_MONTH, y="low:Q", y2="high:Q"),
            alt.Chart(past).mark_line(color=MUTED, strokeWidth=2).encode(BY_MONTH, DOLLARS),
            alt.Chart(past)
            .mark_point(opacity=0, size=200)
            .encode(BY_MONTH, DOLLARS, tooltip=tooltip),
            alt.Chart(future).mark_line(color=colour, strokeWidth=2).encode(BY_MONTH, DOLLARS),
            alt.Chart(future)
            .mark_point(opacity=0, size=200)
            .encode(BY_MONTH, DOLLARS, tooltip=tooltip + limits),
        ),
        width="stretch",
    )
    st.caption(
        "Grey: real sales, with gaps where the data has none. "
        f"Colour: forecast with its {coverage:.0%} range."
    )

    columns = {
        "month": "Quarter",
        "forecast": "Expected",
        "low": "Low",
        "high": "High",
    }
    table = quarterly[quarterly["category"] == category].rename(columns=columns)
    st.subheader("Quarters, $ thousand")
    st.dataframe(
        table[list(columns.values())].astype({"Quarter": str}).round(0),
        hide_index=True,
        width="stretch",
        column_config={
            name: st.column_config.NumberColumn(format="localized")
            for name in ("Expected", "Low", "High")
        },
    )
    st.markdown(
        "Use **Expected** for the budget and **High** to size stock you cannot reorder in time. "
        "**Low** is the amount to commit to early."
    )
    st.download_button(
        "Download the monthly forecast (all categories)",
        monthly.to_csv(index=False, float_format="%.1f"),
        file_name=f"forecast_{year}.csv",
        mime="text/csv",
    )


def accuracy(results: dict[str, Any], category: str) -> None:
    test = results["test"]
    chosen = results["chosen"]["model"]
    own, baseline = test["by_category"][category], test["baseline_by_category"][category]
    first, second = st.columns(2)
    first.metric(f"Average error in {test['year']}", f"{own['wape']:.1%} of sales")
    second.metric("Same month last year, unchanged", f"{baseline['wape']:.1%} of sales")

    rows = pd.read_csv(CONFIG.reports / "test_predictions.csv").query("category == @category")
    rows["month"] = pd.to_datetime(rows["month"])
    tooltip = [
        alt.Tooltip("month:T", format="%B %Y"),
        *(
            alt.Tooltip(f"{name}:Q", format=",.0f")
            for name in ("actual", "forecast", "low", "high")
        ),
    ]
    monthly_axis = alt.Axis(format="%b", tickCount="month")
    base = alt.Chart(rows).encode(alt.X("month:T", title=None, axis=monthly_axis))
    colour = COLOURS[category]
    st.altair_chart(
        alt.layer(
            base.mark_area(color=colour, opacity=0.2).encode(
                alt.Y("low:Q", title="$ thousand"), alt.Y2("high:Q")
            ),
            base.mark_line(color=colour, strokeWidth=2).encode(y="forecast:Q"),
            base.mark_point(color=INK, filled=True, size=70, opacity=1).encode(
                y="actual:Q", tooltip=tooltip
            ),
        ),
        width="stretch",
    )
    st.caption(f"Line: forecast made in December {test['year'] - 1}. Dots: real sales.")

    st.subheader("All models")
    models = pd.DataFrame(
        [
            {
                "Model": f"{name} (chosen)" if name == chosen else name,
                "Error while choosing": results["selection"]["models"][name]["mae"],
                f"Error in {test['year']}": scores["mae"],
            }
            for name, scores in test["models"].items()
            if name != HINDSIGHT
        ]
    )
    st.dataframe(
        models.sort_values("Error while choosing").round(0), hide_index=True, width="stretch"
    )
    st.caption("Average error per category and month, in $ thousand. Lower is better.")


def main() -> None:
    st.set_page_config(page_title="Clothing sales forecast", layout="wide")
    st.title("Clothing sales forecast")
    st.caption(
        "Amounts are as labelled in the Kaggle file. Two of its categories match US Census sales "
        "for the whole country, so do not read them as Walmart's own sales."
    )
    path = CONFIG.artifacts / MODEL_FILE
    if not path.exists():
        st.error("There is no trained model yet. Run `make pipeline`, then reload this page.")
        st.stop()
    model = trained_model(path.stat().st_mtime)
    results = json.loads((CONFIG.reports / "results.json").read_text())

    left, right = st.columns(2)
    category = left.segmented_control(
        "Category", CATEGORIES, format_func=LABELS.__getitem__, default=CATEGORIES[0], required=True
    )
    coverage = right.segmented_control(
        "Share of outcomes the range should hold",
        [0.8, 0.9],
        format_func="{:.0%}".format,
        default=0.8,
        required=True,
    )
    plan_tab, accuracy_tab = st.tabs(["Plan", "How accurate is it?"])
    with plan_tab:
        plan(model, category, coverage)
    with accuracy_tab:
        accuracy(results, category)


main()
