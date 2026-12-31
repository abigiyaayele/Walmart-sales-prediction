"""Command line: `walmart-forecast check | run | forecast`."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from walmart_forecast import pipeline
from walmart_forecast.config import DEFAULT_CONFIG, load_config
from walmart_forecast.data import load_dataset


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="walmart-forecast", description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="load the raw files and check them")
    commands.add_parser("run", help="run the whole pipeline")
    forecast = commands.add_parser("forecast", help="print a forecast from the saved model as CSV")
    forecast.add_argument("--months", type=int, default=12)
    forecast.add_argument("--coverage", type=float, help="share of outcomes the range should hold")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    arguments = _parser().parse_args(argv)
    try:
        config = load_config(arguments.config)
        if arguments.command == "check":
            load_dataset(config.raw)
        elif arguments.command == "run":
            pipeline.run(config)
        else:
            trained = pipeline.load_model(config.artifacts / pipeline.MODEL_FILE)
            coverage = config.coverage if arguments.coverage is None else arguments.coverage
            rows = trained.predict(arguments.months, coverage)
            sys.stdout.write(rows.to_csv(index=False, float_format="%.1f"))
    except (ValueError, FileNotFoundError) as error:
        logging.getLogger(__name__).error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
