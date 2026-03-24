#!/usr/bin/env python3
"""
Standalone chart generation script (default 5-day) extracted from `oldJupyter/generateCharts.ipynb`.

Example usage:

    python app/scripts/generate_charts.py \
        --tickers-file path/to/tickers.txt \
        --start-date 2010-01-01 \
        --end-date 2025-01-01 \
        --lookback-days 20

The script mirrors the notebook behaviour for the 5-day project, including
directory management and chart creation.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import pandas as pd
import re

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

SCRIPT_PATH = Path(__file__).resolve()
APP_DIR = SCRIPT_PATH.parents[1]  # .../app
REPO_ROOT = APP_DIR.parent

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from commonPyLib.helpers.file import AppFolderPath, FileHelper  # noqa: E402
from commonPyLib.fmp import FMP  # noqa: E402
from src.mlResolver.processDataToGraphData import processDataToGraphData  # noqa: E402
from src.mlResolver.createChart import createCharts  # noqa: E402
DEFAULT_LOOKBACK_DAYS = 5  # Backwards-compatible default for 5-day projects
FUTURE_DAYS = 5


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate ML chart PNGs from FMP data."
    )
    parser.add_argument(
        "--project",
        default="basic5D-5",
        help="ML chart project name (default: basic5D-5).",
    )
    parser.add_argument(
        "--tickers",
        help="Comma-separated tickers to process. Mutually inclusive with --tickers-file.",
    )
    parser.add_argument(
        "--tickers-file",
        default=str(SCRIPT_PATH.with_name("tickers.txt")),
        help="Path to a text file containing one ticker per line (default: tickers.txt beside the script).",
    )
    parser.add_argument(
        "--start-date",
        default="2010-01-01",
        help="Historical price start date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--end-date",
        default="2025-01-01",
        help="Historical price end date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=60,
        help="Maximum worker count passed to createCharts (default: 60).",
    )
    parser.add_argument(
        "--fetch-workers",
        type=int,
        default=30,
        help="Number of parallel workers for fetching ticker data (default: 30).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose logging and pass isDebug=True to processing functions.",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Retain the temporary CSVs written to the raw data folder (default: delete).",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=None,
        help="Custom minimum number of price rows required (default: 5-day lookback).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console log level.",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=DEFAULT_LOOKBACK_DAYS,
        help="Number of lookback days used when building chart windows (default: 5).",
    )

    args = parser.parse_args(argv)

    if not args.tickers and not args.tickers_file:
        parser.error("Provide --tickers and/or ensure the default tickers.txt exists.")

    return args


def _tokenize_tickers(text: str) -> List[str]:
    if not text:
        return []
    text = text.split("#", 1)[0]  # Strip inline comments
    text = text.strip()
    if not text:
        return []
    cleaned = text.replace('"', "").replace("'", "")
    tokens = [
        token.strip().upper()
        for token in re.split(r"[,\s]+", cleaned)
        if token.strip()
    ]
    return tokens


def collect_tickers(tickers_arg: str | None, file_path: str | None) -> List[str]:
    tickers: List[str] = []

    if tickers_arg:
        tickers.extend(_tokenize_tickers(tickers_arg))

    if file_path:
        path = Path(file_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Ticker file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                tickers.extend(_tokenize_tickers(line))

    deduped = sorted(set(tickers))
    if not deduped:
        raise ValueError("No tickers collected. Check --tickers/--tickers-file inputs.")
    return deduped


def ensure_project_directories(project_name: str) -> tuple[Path, Path, Path, Path, Path, Path]:
    (
        project_folder_path,
        charts_folder_path,
        models_folder_path,
        raw_data_folder,
        processed_x_file,
        processed_y_file,
    ) = AppFolderPath.getMLChartProjectFolderPath(project_name)

    for folder in (project_folder_path, charts_folder_path, models_folder_path, raw_data_folder):
        FileHelper.createFolderIfNotExists(folder)

    return (
        Path(project_folder_path),
        Path(charts_folder_path),
        Path(models_folder_path),
        Path(raw_data_folder),
        Path(processed_x_file),
        Path(processed_y_file),
    )


def fetch_prices(ticker: str, start_date: str, end_date: str):
    return FMP.getTickerHistoricalPrices(ticker, start_date, end_date)


def write_temp_csv(raw_folder: Path, ticker: str, df: pd.DataFrame) -> Path:
    temp_csv_path = raw_folder / f"{ticker}_temp.csv"
    df.to_csv(temp_csv_path, index=False)
    return temp_csv_path


def process_single_ticker(
    ticker: str,
    start_date: str,
    end_date: str,
    raw_data_folder: Path,
    threshold: int,
    debug: bool,
    keep_temp: bool,
    *,
    lookback_days: int,
) -> Tuple[str, dict, int] | Tuple[str, None, None]:
    """
    Process a single ticker: fetch data, process it, and return graph data.
    
    Returns:
        (ticker, graph_data_dict, chart_count) on success
        (ticker, None, None) on failure or insufficient data
    """
    logger = logging.getLogger("generate_charts")
    try:
        logger.info("Fetching data for %s ...", ticker)
        prices = fetch_prices(ticker, start_date, end_date)
        
        if len(prices) < threshold:
            logger.warning(
                "Skipping %s: not enough rows (%s < %s).",
                ticker,
                len(prices),
                threshold,
            )
            return (ticker, None, None)

        df = pd.DataFrame(
            [
                {
                    "tradingDate": item.date,
                    "open": item.open,
                    "high": item.high,
                    "low": item.low,
                    "close": item.close,
                    "volume": item.volume,
                }
                for item in prices
            ]
        )

        temp_csv_path = write_temp_csv(raw_data_folder, ticker, df)
        ticker_graph_data = processDataToGraphData(
            ticker,
            str(temp_csv_path),
            lookback_days,
            FUTURE_DAYS,
            isDebug=debug,
        )

        if not keep_temp:
            temp_csv_path.unlink(missing_ok=True)

        logger.info("Processed %s: %s charts", ticker, len(ticker_graph_data))
        return (ticker, ticker_graph_data, len(ticker_graph_data))

    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("Error processing %s: %s", ticker, exc)
        return (ticker, None, None)


def generate_charts_from_fmp(
    tickers: Iterable[str],
    start_date: str,
    end_date: str,
    project_name: str,
    *,
    max_workers: int,
    fetch_workers: int,
    recreate: bool,
    debug: bool,
    keep_temp: bool,
    min_samples: int | None,
    lookback_days: int,
) -> None:
    (
        project_folder,
        charts_folder,
        _models_folder,
        raw_data_folder,
        _processed_x_file,
        _processed_y_file,
    ) = ensure_project_directories(project_name)

    logger = logging.getLogger("generate_charts")
    logger.info("Project directory: %s", project_folder)
    logger.info("Charts directory: %s", charts_folder)
    logger.info("Raw data directory: %s", raw_data_folder)

    threshold = min_samples if min_samples is not None else lookback_days
    graph_data = {}
    processed = []
    failed = []

    ticker_list = list(tickers)
    logger.info("Processing %s tickers with %s parallel workers...", len(ticker_list), fetch_workers)

    # Process tickers in parallel
    with ThreadPoolExecutor(max_workers=fetch_workers) as executor:
        # Submit all ticker processing tasks
        future_to_ticker = {
            executor.submit(
                process_single_ticker,
                ticker,
                start_date,
                end_date,
                raw_data_folder,
                threshold,
                debug,
                keep_temp,
                lookback_days=lookback_days,
            ): ticker
            for ticker in ticker_list
        }

        # Collect results as they complete
        for future in as_completed(future_to_ticker):
            ticker = future_to_ticker[future]
            try:
                result_ticker, ticker_graph_data, chart_count = future.result()
                if ticker_graph_data is not None:
                    graph_data.update(ticker_graph_data)
                    processed.append((result_ticker, chart_count))
                else:
                    failed.append((result_ticker, "Insufficient data or processing failed"))
            except Exception as exc:  # pylint: disable=broad-except
                logger.exception("Unexpected error processing %s: %s", ticker, exc)
                failed.append((ticker, str(exc)))

    if not graph_data:
        logger.error("No data was processed successfully. Aborting chart creation.")
        return

    logger.info("Creating charts ... (%s total entries)", len(graph_data))
    createCharts(
        graphData=graph_data,
        lookbackDays=lookback_days,
        chartsFolderPath=str(charts_folder),
        isDebug=debug,
        removeExistingFiles=False,
        isReCreate=recreate,
        maxWorkers=max_workers,
    )

    logger.info("Chart generation complete.")
    logger.info("Processed tickers: %s", len(processed))
    logger.info("Total charts generated: %s", len(graph_data))
    if failed:
        logger.warning("Failed tickers (%s): %s", len(failed), ", ".join(t for t, _ in failed))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    tickers = collect_tickers(args.tickers, args.tickers_file)
    logging.info("Collected %s tickers.", len(tickers))

    generate_charts_from_fmp(
        tickers=tickers,
        start_date=args.start_date,
        end_date=args.end_date,
        project_name=args.project,
        max_workers=args.max_workers,
        fetch_workers=args.fetch_workers,
        recreate=False,
        debug=args.debug,
        keep_temp=args.keep_temp,
        min_samples=args.min_samples,
        lookback_days=args.lookback_days,
    )


if __name__ == "__main__":
    main()

