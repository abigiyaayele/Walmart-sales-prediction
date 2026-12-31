.PHONY: setup check pipeline forecast dashboard test lint format clean

setup:  ## Install the locked dependencies
	uv sync --extra dashboard

check:  ## Load and check the raw data
	uv run walmart-forecast check

pipeline:  ## Check, analyse, compare models, train, forecast and write reports/
	uv run walmart-forecast run

forecast:  ## Print a forecast from the saved model
	uv run walmart-forecast forecast

dashboard:  ## http://localhost:8501
	uv run streamlit run app/dashboard.py

test:
	uv run pytest --cov=walmart_forecast --cov-report=term-missing

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

format:
	uv run ruff check --fix .
	uv run ruff format .

clean:  ## Delete everything `make pipeline` can rebuild outside reports/
	rm -rf artifacts data/processed
