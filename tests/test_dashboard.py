"""Runs the real dashboard script without a browser."""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from walmart_forecast import pipeline

APP = Path(__file__).parents[1] / "app" / "dashboard.py"


@pytest.fixture
def app(config, data):
    path = config.artifacts / pipeline.MODEL_FILE
    if not path.exists():
        results = json.loads((config.reports / "results.json").read_text())
        chosen = results["chosen"]
        trained = pipeline.train_final(data, config, chosen["model"], chosen["setting"])
        pipeline.save_model(trained, path)
    return AppTest.from_file(str(APP), default_timeout=60).run()


def test_it_opens_on_womens_clothing(app):
    assert not app.exception
    assert app.metric[0].label == "2014 sales"
    assert app.metric[0].value == "$46.2M"
    assert app.metric[2].value == "Dec"


def test_changing_category_and_coverage_changes_the_plan(app):
    before = app.metric[1].value
    app.segmented_control[1].set_value(0.9).run()
    assert not app.exception
    assert app.metric[1].value != before
    app.segmented_control[0].set_value("MenClothing").run()
    assert not app.exception
    assert app.metric[0].value == "$9.3M"
