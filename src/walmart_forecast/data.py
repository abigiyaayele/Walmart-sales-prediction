"""Load the raw files, repair their known defects and refuse anything unexpected."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

CATEGORIES = ["WomenClothing", "MenClothing", "OtherClothing"]
SALES_COLUMN = "Sales(In ThousandDollars)"

# Source name -> short name. Series that are constant (party in power) or almost
# empty (advertising: 85 of 96 values are "?") carry no usable signal.
MACRO_COLUMNS = {
    "Monthly Real GDP Index (inMillion$)": "real_gdp",
    "CPI": "cpi",
    "unemployment rate": "unemployment",
    "Earnings or wages  in dollars per hour": "wages",
    "Cotton Monthly Price - US cents per Pound(lbs)": "cotton_price",
}
WEATHER_COLUMNS = {"Temp avg (°C)": "temperature", "Precip. (mm) sum": "precipitation"}


class DataError(ValueError):
    """The input breaks an assumption the pipeline depends on."""


@dataclass(frozen=True)
class Dataset:
    """All inputs on a monthly index. `sales` keeps its gaps as NaN."""

    sales: pd.DataFrame
    macro: pd.DataFrame
    weather: pd.DataFrame
    events: pd.DataFrame


def _require_columns(frame: pd.DataFrame, columns: list[str], source: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise DataError(f"{source}: missing columns {missing}")


def _require_every_month(index: pd.PeriodIndex, source: str) -> None:
    expected = pd.period_range(index.min(), index.max(), freq="M")
    if len(index) != len(expected) or not (index == expected).all():
        raise DataError(f"{source}: months are missing, repeated or out of order")


def load_sales(path: Path) -> pd.DataFrame:
    """Monthly sales in thousand dollars, one column per category.

    Missing sales stay missing. Filling them here would let a later year leak into
    an earlier training window, so each model handles its own gaps.
    """
    raw = pd.read_csv(path)
    _require_columns(raw, ["Year", "Month", "ProductCategory", SALES_COLUMN], path.name)
    unknown = sorted(set(raw["ProductCategory"]) - set(CATEGORIES))
    if unknown:
        raise DataError(f"{path.name}: unknown categories {unknown}")
    if not raw["Month"].between(1, 12).all():
        raise DataError(f"{path.name}: Month must be between 1 and 12")
    if raw.duplicated(["Year", "Month", "ProductCategory"]).any():
        raise DataError(f"{path.name}: more than one row for a month and category")
    values = pd.to_numeric(raw[SALES_COLUMN], errors="coerce")
    if (values.isna() & raw[SALES_COLUMN].notna()).any():
        raise DataError(f"{path.name}: sales contain text")
    if (values <= 0).any():
        raise DataError(f"{path.name}: sales must be positive")

    raw = raw.assign(
        month=pd.to_datetime(raw[["Year", "Month"]].assign(Day=1)).dt.to_period("M"),
        sales=values,
    )
    sales = raw.pivot_table(
        index="month", columns="ProductCategory", values="sales", dropna=False, aggfunc="first"
    )
    sales = sales.reindex(columns=CATEGORIES).astype(float)
    sales.columns.name = None
    _require_every_month(pd.PeriodIndex(sales.index), path.name)
    return sales


def load_macro(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path)
    raw.columns = raw.columns.str.strip()
    _require_columns(raw, ["Year-Month", *MACRO_COLUMNS], path.name)
    months = pd.to_datetime(raw["Year-Month"], format="%Y - %b").dt.to_period("M")
    macro = raw[list(MACRO_COLUMNS)].rename(columns=MACRO_COLUMNS)
    macro = macro.apply(pd.to_numeric).set_index(pd.PeriodIndex(months, name="month"))
    _require_every_month(pd.PeriodIndex(macro.index), path.name)
    if macro.isna().any().any():
        raise DataError(f"{path.name}: missing values in {list(macro.columns[macro.isna().any()])}")
    return macro


def _weather_number(value: object) -> float:
    """'T' is a trace of rain, too little to measure. '-' means not recorded."""
    text = str(value).strip().replace("\N{MINUS SIGN}", "-").replace("- ", "-")
    if text == "T":
        return 0.0
    if text in {"-", "", "nan"}:
        return np.nan
    return float(text)


def load_weather(path: Path) -> pd.DataFrame:
    """Monthly mean temperature and total precipitation for one unnamed station.

    The Year column says 2009 on every sheet, so the year comes from the sheet name.
    """
    monthly = []
    for sheet, raw in pd.read_excel(path, sheet_name=None).items():
        raw.columns = raw.columns.str.replace("\N{NO-BREAK SPACE}", " ")
        _require_columns(raw, ["Month", *WEATHER_COLUMNS], f"{path.name} [{sheet}]")
        months = pd.to_datetime(f"{sheet} " + raw["Month"], format="%Y %b").dt.to_period("M")
        daily = pd.DataFrame(
            {short: raw[name].map(_weather_number) for name, short in WEATHER_COLUMNS.items()}
        )
        # Mean daily rain, not the sum, so that days without a reading do not count as dry.
        monthly.append(daily.groupby(months.rename("month")).mean())
    weather = pd.concat(monthly).sort_index()
    _require_every_month(pd.PeriodIndex(weather.index), path.name)
    if weather.isna().any().any():
        raise DataError(f"{path.name}: a month has no readings")
    return weather


def load_events(path: Path) -> pd.DataFrame:
    """Holidays and events with their real dates.

    Excel read "19-Jan" as January 2019 and "31-Oct" as October 1931, so the last two
    digits of the stored year are the day of the month.
    """
    raw = pd.read_excel(path)
    _require_columns(raw, ["Year", "MonthDate", "Event", "DayCategory"], path.name)
    stored = pd.to_datetime(raw["MonthDate"])
    dates = pd.to_datetime(
        {"year": raw["Year"], "month": stored.dt.month, "day": stored.dt.year % 100},
        errors="coerce",
    )
    if dates.isna().any():
        raise DataError(f"{path.name}: rows {list(raw.index[dates.isna()])} have no valid date")
    return pd.DataFrame(
        {"date": dates, "event": raw["Event"].str.strip(), "kind": raw["DayCategory"].str.strip()}
    )


def load_dataset(raw_dir: Path) -> Dataset:
    data = Dataset(
        sales=load_sales(raw_dir / "train.csv"),
        macro=load_macro(raw_dir / "macro_economic.xlsx"),
        weather=load_weather(raw_dir / "WeatherData.xlsx"),
        events=load_events(raw_dir / "Events_HolidaysData.xlsx"),
    )
    gaps = int(data.sales.isna().sum().sum())
    log.info("loaded %d months of sales, %d values missing", len(data.sales), gaps)
    return data


def outliers(sales: pd.DataFrame, threshold: float = 3.5) -> pd.DataFrame:
    """Months that sit far from their category's usual seasonal pattern.

    Uses the robust z-score of year-on-year growth. The result is reported, never
    removed: real demand shocks should stay in the history.
    """
    growth = np.log(sales).diff(12)
    centre = growth.median()
    spread = 1.4826 * (growth - centre).abs().median()
    scores = ((growth - centre) / spread).rename_axis("month").reset_index()
    scores = scores.melt("month", var_name="category", value_name="robust_z")
    return scores[scores["robust_z"].abs() > threshold].reset_index(drop=True)
