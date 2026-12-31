from pathlib import Path

import pytest

from walmart_forecast.config import Config, load_config
from walmart_forecast.data import Dataset, load_dataset

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="session")
def config() -> Config:
    return load_config(ROOT / "configs/default.toml")


@pytest.fixture(scope="session")
def data(config: Config) -> Dataset:
    return load_dataset(config.raw)
