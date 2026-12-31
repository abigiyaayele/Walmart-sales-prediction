"""Settings, read from a TOML file."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DEFAULT_CONFIG = Path("configs/default.toml")


@dataclass(frozen=True)
class Config:
    raw: Path
    external: Path
    processed: Path
    artifacts: Path
    reports: Path
    horizon: int
    min_train_months: int
    selection_end: pd.Period
    test_year: int
    coverage: float
    seed: int

    def __post_init__(self) -> None:
        if not 0 < self.coverage < 1:
            raise ValueError(f"coverage must be between 0 and 1, got {self.coverage}")
        if self.horizon < 1 or self.min_train_months < 24:
            raise ValueError("horizon must be at least 1 and min_train_months at least 24")
        if self.selection_end.year >= self.test_year:
            raise ValueError("selection_end must fall before the test year")


def load_config(path: Path = DEFAULT_CONFIG) -> Config:
    """Read settings. Relative paths are resolved from the parent of the config folder."""
    path = path.resolve()
    with path.open("rb") as handle:
        values = tomllib.load(handle)
    root = path.parent.parent
    backtest = values["backtest"]
    return Config(
        **{
            name: root / values["paths"][name]
            for name in ("raw", "external", "processed", "artifacts", "reports")
        },
        horizon=backtest["horizon"],
        min_train_months=backtest["min_train_months"],
        selection_end=pd.Period(backtest["selection_end"], freq="M"),
        test_year=backtest["test_year"],
        coverage=values["intervals"]["coverage"],
        seed=values["model"]["seed"],
    )
