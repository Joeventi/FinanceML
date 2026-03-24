#!/usr/bin/env python3
"""
Standalone chart processing script extracted from `jupyter/process_charts_local.ipynb`.

This script processes existing chart PNG files and CSV data to generate processedX.npy
and processedChange.npy files for machine learning training.

Example usage:

    python app/scripts/process_charts.py \
        --project basic5D-5 \
        --batch-size 1000 \
        --use-dml
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import psutil
from concurrent.futures import ThreadPoolExecutor, as_completed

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
from src.mlResolver.chartTransformerDML import chartDataTransformersDML  # noqa: E402
from src.mlResolver.chartTransformerOptimized import chartDataTransformersOptimized, TimeoutRestartException  # noqa: E402
from src.mlResolver.processDataToGraphData import processDataToGraphData  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def check_memory_usage() -> bool:
    """Check current memory usage and warn if too high."""
    memory = psutil.virtual_memory()
    memory_gb = memory.used / (1024**3)
    total_gb = memory.total / (1024**3)
    percent = memory.percent

    logging.info(f"Memory: {memory_gb:.1f}GB / {total_gb:.1f}GB ({percent:.1f}%)")

    if percent > 85:
        logging.warning("⚠️  WARNING: Memory usage is very high!")
        return False
    elif percent > 75:
        logging.warning("⚠️  Memory usage is high, consider reducing batch size")

    return True


def force_garbage_collection() -> None:
    """Force garbage collection to free memory."""
    gc.collect()
    logging.debug("🗑️  Forced garbage collection")


def progress_callback(status: dict) -> None:
    """Progress callback with memory monitoring."""
    if "current_batch" in status:
        batch = status["current_batch"]
        total = status["total_batches"]
        processed = status.get("processed_count", 0)
        failed = status.get("failed_count", 0)
        speed = status.get("charts_per_second", None)
        msg = f"Batch {batch}/{total} - Processed: {processed}, Failed: {failed}"
        if speed is not None:
            msg += f", Speed: {speed:.1f} charts/sec"
        logging.info(msg)

        # Check memory every 5 batches
        if batch % 5 == 0:
            if not check_memory_usage():
                logging.error("🛑 Stopping due to high memory usage!")
                raise MemoryError("Memory usage too high, stopping processing")
            force_garbage_collection()


def check_corrupted_files(file_paths: list[str]) -> None:
    """Check for corrupted files and delete them if found."""
    logging.info("Checking for corrupted files...")
    for file_path in file_paths:
        if os.path.exists(file_path):
            try:
                # Try to load the file to check if it's corrupted
                if file_path.endswith(".npy"):
                    np.load(file_path, allow_pickle=True)
                    logging.info(f"✅ {file_path} is valid")
                else:
                    logging.info(f"✅ {file_path} exists")
            except Exception as e:
                logging.warning(f"❌ {file_path} is corrupted: {e}")
                logging.info(f"🗑️  Deleting corrupted file...")
                try:
                    os.remove(file_path)
                    logging.info(f"✅ Deleted {file_path}")
                except Exception as delete_e:
                    logging.error(f"❌ Failed to delete {file_path}: {delete_e}")
        else:
            logging.info(f"ℹ️  {file_path} does not exist (will be created)")


def load_processed_meta_file(meta_path: Path, logger: logging.Logger) -> set[str]:
    """Load existing processed metadata file names, if the file exists."""
    processed_names: set[str] = set()

    if not meta_path.exists():
        return processed_names

    try:
        with meta_path.open("r", encoding="utf-8") as f:
            meta_data = json.load(f)
        for entry in meta_data:
            name = entry.get("fileName")
            if name:
                processed_names.add(name)
        logger.info(
            f"Loaded {len(processed_names):,} existing chart names from {meta_path.name}"
        )
    except Exception as exc:
        logger.warning(
            "⚠️  Failed to load processed metadata from %s: %s. "
            "Continuing without metadata deduplication.",
            meta_path,
            exc,
        )

    return processed_names


def _load_ticker_dataframe(
    ticker: str,
    raw_data_folder: Path,
    cache: dict[str, pd.DataFrame | None],
    logger: logging.Logger,
) -> pd.DataFrame | None:
    """Load and cache a ticker CSV, returning a sorted DataFrame."""
    if ticker in cache:
        return cache[ticker]

    candidates = [
        raw_data_folder / f"{ticker}_temp.csv",
        raw_data_folder / f"{ticker}.csv",
    ]

    for candidate in candidates:
        if candidate.exists():
            try:
                df = pd.read_csv(candidate)
                if "tradingDate" not in df.columns or "close" not in df.columns:
                    logger.warning(
                        "⚠️  Missing columns in %s for ticker %s; skipping", candidate, ticker
                    )
                    continue

                df["tradingDate"] = pd.to_datetime(df["tradingDate"])
                df = df.sort_values("tradingDate").reset_index(drop=True)
                cache[ticker] = df
                return df
            except Exception as exc:
                logger.warning(
                    "⚠️  Failed to load CSV %s for %s: %s", candidate, ticker, exc
                )

    logger.warning("⚠️  No CSV data found for ticker %s", ticker)
    cache[ticker] = None
    return None


def _compute_delayed_change_vector(
    df: pd.DataFrame,
    asof_date: str,
    purchase_delay: int,
    future_days: int,
) -> list[float] | None:
    """
    Compute change percentages using the closing price purchase_delay trading days after the as-of date.
    Returns None if data is insufficient.
    """
    if df is None or purchase_delay < 0:
        return None

    if "tradingDate" not in df.columns or "close" not in df.columns:
        return None

    asof_ts = pd.to_datetime(asof_date)
    idx_list = df.index[df["tradingDate"] == asof_ts].tolist()
    if not idx_list:
        return None

    asof_idx = idx_list[0]
    purchase_idx = asof_idx + purchase_delay
    target_end_idx = purchase_idx + future_days

    if purchase_idx >= len(df) or target_end_idx >= len(df):
        return None

    base_close = float(df.loc[purchase_idx, "close"])
    delayed_changes: list[float] = []

    for day in range(1, future_days + 1):
        next_idx = purchase_idx + day
        if next_idx >= len(df):
            return None
        next_close = float(df.loc[next_idx, "close"])
        change_pct = ((next_close - base_close) / base_close) * 100.0
        delayed_changes.append(change_pct)

    return delayed_changes


def _build_delay_change_path(base_path: Path, purchase_delay: int) -> Path:
    """Derive the processedChange-delayN filename from the base processedChange path."""
    base_name = base_path.name
    if base_name.startswith("processedChange"):
        suffix = base_name[len("processedChange") :]
    else:
        suffix = base_path.suffix
    delay_name = f"processedChange-delay{purchase_delay}{suffix}"
    return base_path.with_name(delay_name)


def _build_delay_meta_path(base_meta_path: Path, purchase_delay: int) -> Path:
    """Derive the processedMeta-delayN filename from the base processedMeta path."""
    base_name = base_meta_path.name
    if base_name.startswith("processedMeta"):
        suffix = base_name[len("processedMeta") :]
        # Handle both .json and -test.json
        if suffix.endswith(".json"):
            delay_name = f"processedMeta-delay{purchase_delay}{suffix}"
        else:
            delay_name = f"processedMeta-delay{purchase_delay}.json"
    else:
        delay_name = f"processedMeta-delay{purchase_delay}.json"
    return base_meta_path.with_name(delay_name)


def generate_delayed_change_file(
    processed_meta_file: Path,
    raw_data_folder: Path,
    purchase_delay: int,
    future_days: int,
    processed_change_file: Path,
    processed_x_file: Path,
    logger: logging.Logger,
) -> None:
    """Generate delayed processedChange and processedMeta files when purchase_delay > 0."""
    if purchase_delay <= 0:
        return

    delay_change_path = _build_delay_change_path(processed_change_file, purchase_delay)
    delay_meta_path = _build_delay_meta_path(processed_meta_file, purchase_delay)
    
    logger.info(
        "🕒 purchase_delay=%s detected. Creating delayed files:",
        purchase_delay,
    )
    logger.info(f"   Change file: {delay_change_path}")
    logger.info(f"   Metadata file: {delay_meta_path}")

    # Try to load chart names from metadata first, fall back to processedX.npy
    chart_names: list[str] = []
    existing_meta_entries: list[dict] = []
    
    if processed_meta_file.exists():
        try:
            with processed_meta_file.open("r", encoding="utf-8") as f:
                existing_meta_entries = json.load(f)
            if isinstance(existing_meta_entries, list) and len(existing_meta_entries) > 0:
                for entry in existing_meta_entries:
                    if isinstance(entry, dict):
                        chart_name = entry.get("fileName")
                        if chart_name:
                            chart_names.append(chart_name)
        except Exception as exc:
            logger.warning("⚠️  Failed to load metadata file: %s. Falling back to processedX.npy", exc)
    
    # Fall back to reading chart names from processedX.npy if metadata is empty/missing
    if not chart_names and processed_x_file.exists():
        try:
            x_data = np.load(processed_x_file, allow_pickle=True)
            if len(x_data) > 0:
                # V2 format: [[chart_name, matrix], ...]
                if isinstance(x_data[0], (list, np.ndarray)) and len(x_data[0]) >= 2:
                    for item in x_data:
                        if len(item) >= 2:
                            chart_name = item[0]
                            if chart_name:
                                chart_names.append(chart_name)
                logger.info(f"📋 Loaded {len(chart_names)} chart names from processedX.npy")
        except Exception as exc:
            logger.error("❌ Failed to load chart names from processedX.npy: %s", exc)
            return
    
    if not chart_names:
        logger.error(
            "❌ No chart names found in metadata or processedX.npy. Cannot generate delayed change file."
        )
        return

    logger.info(f"📊 Processing {len(chart_names)} charts for delayed change calculation")

    # Build lookup map from existing metadata
    meta_lookup: dict[str, dict] = {}
    for entry in existing_meta_entries:
        if isinstance(entry, dict):
            chart_name = entry.get("fileName")
            if chart_name:
                meta_lookup[chart_name] = entry

    ticker_cache: dict[str, pd.DataFrame | None] = {}
    delayed_changes: list[list[float]] = []
    delayed_meta_entries: list[dict] = []
    skipped = 0
    computed = 0

    for chart_name in chart_names:
        parts = chart_name.split("_")
        if len(parts) < 3:
            logger.debug("Skipping malformed chart name: %s", chart_name)
            skipped += 1
            delayed_changes.append([0.0] * future_days)
            delayed_meta_entries.append({
                "fileName": chart_name,
                "initialDate": "unknown",
                "asOfDate": "unknown",
                "predictionDate": "unknown",
                "asOfDateClose": 0.0,
                "predictionClose": 0.0,
                "change": 0.0,
                "source": "delayed_fallback",
            })
            continue

        ticker = parts[0]
        initial_date = parts[1] if len(parts) >= 4 else "unknown"
        asof_date = parts[2]
        prediction_date = parts[3] if len(parts) >= 4 else "unknown"

        existing_meta = meta_lookup.get(chart_name, {})

        df = _load_ticker_dataframe(ticker, raw_data_folder, ticker_cache, logger)
        delayed_vector = _compute_delayed_change_vector(
            df, asof_date, purchase_delay, future_days
        )

        if delayed_vector is None:
            skipped += 1
            delayed_changes.append([0.0] * future_days)
            delayed_meta_entries.append({
                "fileName": chart_name,
                "initialDate": existing_meta.get("initialDate", initial_date),
                "asOfDate": existing_meta.get("asOfDate", asof_date),
                "predictionDate": existing_meta.get("predictionDate", prediction_date),
                "asOfDateClose": 0.0,
                "predictionClose": 0.0,
                "change": 0.0,
                "source": "delayed_fallback",
            })
        else:
            computed += 1
            delayed_changes.append(delayed_vector)
            
            # Calculate delayed prices for metadata
            purchase_close = 0.0
            delayed_prediction_close = 0.0
            delayed_change = 0.0
            
            if df is not None and "tradingDate" in df.columns and "close" in df.columns:
                try:
                    asof_ts = pd.to_datetime(asof_date)
                    idx_list = df.index[df["tradingDate"] == asof_ts].tolist()
                    if idx_list:
                        asof_idx = idx_list[0]
                        purchase_idx = asof_idx + purchase_delay
                        prediction_idx = purchase_idx + future_days
                        
                        if purchase_idx < len(df) and prediction_idx < len(df):
                            purchase_close = float(df.loc[purchase_idx, "close"])
                            delayed_prediction_close = float(df.loc[prediction_idx, "close"])
                            delayed_change = ((delayed_prediction_close - purchase_close) / purchase_close) if purchase_close > 0 else 0.0
                except Exception:
                    pass
            
            delayed_meta_entries.append({
                "fileName": chart_name,
                "initialDate": existing_meta.get("initialDate", initial_date),
                "asOfDate": existing_meta.get("asOfDate", asof_date),
                "predictionDate": existing_meta.get("predictionDate", prediction_date),
                "asOfDateClose": purchase_close,
                "predictionClose": delayed_prediction_close,
                "change": delayed_change,
                "source": "delayed",
            })

    if not delayed_changes:
        logger.error("❌ No delayed change data calculated; skipping file creation.")
        return

    # Save delayed change file
    np.save(delay_change_path, np.array(delayed_changes, dtype=np.float32))
    logger.info(
        "💾 Saved delayed change file to %s (computed=%s, fallback=%s, total=%s)",
        delay_change_path,
        computed,
        skipped,
        len(delayed_changes),
    )

    # Save delayed metadata file
    try:
        with delay_meta_path.open("w", encoding="utf-8") as f:
            json.dump(delayed_meta_entries, f, ensure_ascii=False, indent=2)
        logger.info(
            "💾 Saved delayed metadata file to %s (%s entries)",
            delay_meta_path,
            len(delayed_meta_entries),
        )
    except Exception as exc:
        logger.error("❌ Failed to save delayed metadata file: %s", exc)


def fetch_fmp_data_for_chart(
    ticker: str,
    asof_date: str,
    lookback_days: int,
    future_days: int,
    logger: logging.Logger,
) -> dict | None:
    """
    Fetch real FMP data for a specific chart when CSV data is not available.
    
    Returns:
        dict with chart data on success, None on failure
    """
    try:
        # Parse the as-of date
        asof_ts = pd.to_datetime(asof_date)
        
        # Fetch historical data from FMP
        # Get extra days to account for weekends/holidays
        start_date = (asof_ts - timedelta(days=lookback_days * 2)).strftime("%Y-%m-%d")
        end_date = (asof_ts + timedelta(days=future_days * 2)).strftime("%Y-%m-%d")
        
        logger.debug(f"Fetching FMP data for {ticker} from {start_date} to {end_date}")
        prices = FMP.getTickerHistoricalPrices(ticker, start_date, end_date)
        
        if not prices:
            logger.warning(f"No FMP data returned for {ticker}")
            return None
        
        # Convert to DataFrame
        df = pd.DataFrame([
            {
                "tradingDate": item.date,
                "close": item.close,
            }
            for item in prices
        ])
        df["tradingDate"] = pd.to_datetime(df["tradingDate"])
        df = df.sort_values("tradingDate").reset_index(drop=True)
        
        # Find the as-of date
        idx_list = df.index[df["tradingDate"] == asof_ts].tolist()
        if not idx_list:
            logger.warning(f"As-of date {asof_date} not found in FMP data for {ticker}")
            return None
        
        idx = idx_list[0]
        
        # Ensure we have enough lookback data
        if idx < lookback_days - 1:
            logger.warning(f"Not enough lookback data for {ticker} on {asof_date}")
            return None
        
        # Calculate future changes
        base_close = float(df.loc[idx, "close"])
        future_changes = []
        prediction_close = base_close
        
        for d in range(1, future_days + 1):
            if idx + d < len(df):
                future_close = float(df.loc[idx + d, "close"])
                change_pct = ((future_close - base_close) / base_close) * 100.0
                future_changes.append(change_pct)
                if d == future_days:
                    prediction_close = future_close
            else:
                logger.warning(f"Not enough future data for {ticker} on {asof_date}")
                return None
        
        # Ensure we have all future days
        if len(future_changes) < future_days:
            logger.warning(f"Incomplete future data for {ticker} on {asof_date}")
            return None
        
        # Get close prices for lookback period
        close_prices = list(df.loc[max(0, idx - lookback_days + 1):idx, "close"])
        
        # Build chart data entry
        change = (prediction_close - base_close) / base_close
        chart_data = {
            "asOfDate": asof_date,
            "asOfDateClose": base_close,
            "predictionClose": prediction_close,
            "change": change,
            "dataObj": {"close": close_prices},
            "futureChanges": future_changes,
        }
        
        logger.debug(f"✅ Fetched real FMP data for {ticker} on {asof_date}: change={change:.4f}")
        return chart_data
        
    except Exception as e:
        logger.warning(f"Failed to fetch FMP data for {ticker} on {asof_date}: {e}")
        return None


def build_graph_data(
    charts_folder: Path,
    raw_data_folder: Path,
    lookback_days: int,
    future_days: int,
    max_items: int | None,
    logger: logging.Logger,
    processed_chart_names: set[str] | None = None,
) -> dict:
    """Build graph_data from existing chart files and CSV data, fetching from FMP when needed."""
    logger.info("Scanning existing charts and CSV data...")

    # Find all PNG files in the charts folder
    chart_files = list(charts_folder.glob("*.png"))
    logger.info(f"Found {len(chart_files)} chart files in {charts_folder}")

    # Find all CSV temp files in the rawData folder
    csv_files = list(raw_data_folder.glob("*_temp.csv"))
    logger.info(f"Found {len(csv_files)} temp CSV files in {raw_data_folder}")

    # Build graph_data from existing chart files and CSV data
    graph_data = {}
    chart_count = 0
    csv_hit_count = 0
    fmp_fetch_count = 0
    skipped_count = 0
    already_processed_skipped = 0
    processed_chart_names = processed_chart_names or set()

    # First, load ticker CSVs to enable computing changes by as-of date + next N trading days
    csv_data_cache = {}
    _ticker_to_df = {}
    for csv_file in csv_files:
        try:
            # Ticker inferred from temp filename (strip _temp suffix)
            ticker = csv_file.stem[:-5] if csv_file.stem.endswith("_temp") else csv_file.stem

            df = pd.read_csv(csv_file)
            # Ensure tradingDate parsed and sorted ascending
            if "tradingDate" in df.columns:
                df["tradingDate"] = pd.to_datetime(df["tradingDate"])
                df = df.sort_values("tradingDate").reset_index(drop=True)
            _ticker_to_df[ticker] = df

            # Prebuild cache using the existing pipeline
            try:
                ticker_graph_data = processDataToGraphData(
                    ticker, str(csv_file), lookback_days, future_days, isDebug=False
                )
                csv_data_cache.update(ticker_graph_data)
                logger.info(f"Loaded CSV data for {ticker}: {len(ticker_graph_data)} charts")
            except Exception as _e2:
                logger.debug(f"Note: Skipped prebuilding cache for {ticker}: {_e2}")
        except Exception as e:
            logger.warning(f"Warning: Could not load CSV {csv_file}: {e}")

    # Now match chart files with CSV data or fetch from FMP
    for chart_file in chart_files:
        # Extract chart name from filename (remove .png extension)
        chart_name = chart_file.stem
        if chart_name in processed_chart_names:
            already_processed_skipped += 1
            continue
        parts = chart_name.split("_")
        chart_ticker = parts[0] if len(parts) >= 4 else parts[0]
        initial_date = parts[1] if len(parts) >= 4 else None
        asof_date = parts[2] if len(parts) >= 4 else None
        prediction_date = parts[3] if len(parts) >= 4 else None

        used_real = False

        # Strategy 1: Try direct cache hit
        if chart_name in csv_data_cache:
            graph_data[chart_name] = csv_data_cache[chart_name]
            used_real = True
            csv_hit_count += 1
            logger.debug(f"Using CSV cache data for {chart_name}")
        
        # Strategy 2: Try to compute from ticker CSV
        elif asof_date is not None:
            df = _ticker_to_df.get(chart_ticker)
            if df is not None:
                try:
                    asof_ts = pd.to_datetime(asof_date)
                    idx_list = df.index[df["tradingDate"] == asof_ts].tolist()
                    if idx_list:
                        idx = idx_list[0]
                        base_close = float(df.loc[idx, "close"])
                        future_changes = []
                        valid_future_data = True
                        
                        for d in range(1, future_days + 1):
                            if idx + d < len(df):
                                future_close = float(df.loc[idx + d, "close"])
                                change_pct = ((future_close - base_close) / base_close) * 100.0
                                future_changes.append(change_pct)
                            else:
                                valid_future_data = False
                                break
                        
                        if valid_future_data and len(future_changes) == future_days:
                            graph_data[chart_name] = {
                                "initialDate": initial_date or "unknown",
                                "asOfDate": asof_date,
                                "predictionDate": prediction_date or "unknown",
                                "asOfDateClose": base_close,
                                "predictionClose": float(
                                    df.loc[min(idx + future_days, len(df) - 1), "close"]
                                ),
                                "change": (
                                    float(df.loc[min(idx + future_days, len(df) - 1), "close"])
                                    - base_close
                                )
                                / base_close,
                                "dataObj": {
                                    "close": list(
                                        df.loc[max(0, idx - lookback_days + 1) : idx, "close"]
                                    )
                                },
                                "futureChanges": future_changes,
                            }
                            used_real = True
                            csv_hit_count += 1
                            logger.debug(f"Using computed CSV data for {chart_name}")
                except Exception as _e3:
                    logger.debug(f"CSV computation failed for {chart_name}: {_e3}")
        
        # Strategy 3: Fetch from FMP if CSV data not available
        if not used_real and asof_date is not None and chart_ticker:
            logger.info(f"📡 Fetching FMP data for {chart_name} (no CSV match)")
            fmp_data = fetch_fmp_data_for_chart(
                chart_ticker, asof_date, lookback_days, future_days, logger
            )
            if fmp_data is not None:
                graph_data[chart_name] = {
                    "initialDate": initial_date or "unknown",
                    "asOfDate": asof_date,
                    "predictionDate": prediction_date or "unknown",
                    **fmp_data,
                }
                used_real = True
                fmp_fetch_count += 1
                logger.info(f"✅ Using FMP data for {chart_name}")

        # Strategy 4: Skip chart if no real data available
        if not used_real:
            logger.warning(f"⚠️  SKIPPING {chart_name} - no real data available (CSV or FMP)")
            skipped_count += 1
            continue  # Skip this chart entirely

        chart_count += 1

        # Respect MAX_ITEMS cap if provided
        if max_items is not None and max_items > 0 and chart_count >= max_items:
            break

    logger.info(f"\n📊 Graph Data Summary:")
    logger.info(f"  Total charts found: {len(chart_files)}")
    logger.info(f"  Charts with CSV data: {csv_hit_count}")
    logger.info(f"  Charts fetched from FMP: {fmp_fetch_count}")
    logger.info(f"  Charts skipped (already processed): {already_processed_skipped}")
    logger.info(f"  Charts skipped (no data): {skipped_count}")
    logger.info(f"  Total charts in graph_data: {len(graph_data)}")
    logger.info(f"  Real data percentage: 100% (no dummy data)")

    return graph_data


def _parse_charts_tickers_and_date_range(
    charts_folder: Path,
    raw_data_folder: Path,
    lookback_days: int,
    future_days: int,
    max_items: int | None,
    logger: logging.Logger,
) -> dict:
    """Scan chart filenames to extract unique tickers and global as-of date range."""
    chart_files = list(charts_folder.glob("*.png"))
    tickers: set[str] = set()
    asof_dates: list[datetime] = []
    for chart_file in chart_files:
        name = chart_file.stem
        parts = name.split("_")
        if len(parts) >= 4:
            tickers.add(parts[0])
            try:
                asof_dates.append(pd.to_datetime(parts[2]))
            except Exception:
                continue
        elif parts:
            tickers.add(parts[0])
    min_asof = min(asof_dates) if asof_dates else None
    max_asof = max(asof_dates) if asof_dates else None
    return {
        "tickers": tickers,
        "min_asof": min_asof,
        "max_asof": max_asof,
        "total_charts": len(chart_files),
    }


def _ensure_csv_for_tickers(
    tickers: set[str],
    raw_data_folder: Path,
    min_asof: datetime | None,
    max_asof: datetime | None,
    lookback_days: int,
    future_days: int,
    logger: logging.Logger,
    fetch_workers: int = 30,
) -> None:
    """Ensure one CSV per unique ticker exists and covers the required date range."""
    if not tickers:
        return
    # Compute desired fetch window
    if min_asof and max_asof:
        start_date = (min_asof - timedelta(days=lookback_days * 2)).strftime("%Y-%m-%d")
        end_date = (max_asof + timedelta(days=future_days * 2)).strftime("%Y-%m-%d")
    else:
        # Fallback wide range
        start_date = "2010-01-01"
        end_date = "2025-01-01"

    raw_data_folder.mkdir(parents=True, exist_ok=True)

    for ticker in sorted(tickers):
        # Only use temp CSVs
        temp_csv = raw_data_folder / f"{ticker}_temp.csv"
        existing_csv: Path | None = temp_csv if temp_csv.exists() else None

        needs_fetch = True
        if existing_csv is not None:
            try:
                df = pd.read_csv(existing_csv, usecols=["tradingDate", "close"])
                if "tradingDate" in df.columns:
                    df["tradingDate"] = pd.to_datetime(df["tradingDate"])
                    earliest = df["tradingDate"].min()
                    latest = df["tradingDate"].max()
                    # Require coverage of the requested window with some tolerance
                    covers_start = min_asof is None or earliest <= pd.to_datetime(start_date)
                    covers_end = max_asof is None or latest >= pd.to_datetime(end_date)
                    has_rows = len(df) >= (lookback_days + future_days + 10)
                    if covers_start and covers_end and has_rows:
                        needs_fetch = False
                    else:
                        logger.info(f"CSV for {ticker} insufficient coverage; will refetch")
            except Exception as e:
                logger.debug(f"CSV check failed for {ticker}: {e}; will refetch")

        # Collect tickers requiring fetch
        if needs_fetch:
            if "tickers_to_fetch" not in locals():
                tickers_to_fetch: list[str] = []
            tickers_to_fetch.append(ticker)

    # Nothing to fetch
    if "tickers_to_fetch" not in locals() or not tickers_to_fetch:
        logger.info("All required ticker CSVs already present with sufficient coverage.")
        return

    logger.info(f"Fetching CSVs for {len(tickers_to_fetch)} tickers using {fetch_workers} workers...")

    def _fetch_and_write_csv(t: str) -> tuple[str, bool, int | None, str | None]:
        """Return (ticker, success, rows, error)."""
        try:
            prices = FMP.getTickerHistoricalPrices(t, start_date, end_date)
            if not prices:
                return (t, False, None, "no_data")
            rows = [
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
            # Enforce exact column order and header
            df = pd.DataFrame(rows, columns=["tradingDate", "open", "high", "low", "close", "volume"])
            df.to_csv(raw_data_folder / f"{t}_temp.csv", index=False)
            return (t, True, len(df), None)
        except Exception as e:
            return (t, False, None, str(e))

    successes = 0
    failures = 0
    with ThreadPoolExecutor(max_workers=max(1, fetch_workers)) as executor:
        futures = {executor.submit(_fetch_and_write_csv, t): t for t in tickers_to_fetch}
        for fut in as_completed(futures):
            t = futures[fut]
            try:
                ticker_, ok, rows, err = fut.result()
                if ok:
                    successes += 1
                    logger.info(f"✅ Wrote CSV for {ticker_}: {rows} rows")
                else:
                    failures += 1
                    logger.warning(f"⚠️  Failed to fetch/write CSV for {ticker_}: {err}")
            except Exception as e:
                failures += 1
                logger.warning(f"⚠️  Exception fetching CSV for {t}: {e}")

    logger.info(f"CSV fetch complete. Success: {successes}, Failed: {failures}")

    return


def process_charts(
    project_name: str,
    lookback_days: int,
    future_days: int,
    batch_size: int,
    use_dml: bool,
    test_mode: bool,
    max_items: int | None,
    max_workers: int,
    threshold: float,
    purchase_delay: int = 0,
    fetch_workers: int = 30,
    tickers_per_file: int | None = None,
) -> None:
    """Process existing charts and generate processedX.npy and processedChange.npy files."""
    logger = logging.getLogger("process_charts")

    # Get project folder paths
    (
        project_folder_path,
        charts_folder_path,
        _models_folder_path,
        raw_data_folder,
        processed_x_file,
        _processed_y_file,
    ) = AppFolderPath.getMLChartProjectFolderPath(project_name)

    # Determine processed change file path
    if test_mode:
        processed_change_file = str(Path(project_folder_path) / "processedChange-test.npy")
        processed_x_file = str(Path(project_folder_path) / "processedX-test.npy")
        processed_meta_file = str(Path(project_folder_path) / "processedMeta-test.json")
    else:
        processed_change_file = str(Path(project_folder_path) / "processedChange.npy")
        processed_x_file = str(Path(project_folder_path) / "processedX.npy")
        processed_meta_file = str(Path(project_folder_path) / "processedMeta.json")

    charts_folder = Path(charts_folder_path)
    raw_data_folder_path = Path(raw_data_folder)

    if purchase_delay < 0:
        logger.warning("purchase_delay cannot be negative. Defaulting to 0.")
        purchase_delay = 0

    logger.info("Configuration:")
    logger.info(f"Project: {project_name}")
    logger.info(f"Lookback: {lookback_days} days, Future: {future_days} days")
    logger.info(f"Purchase delay: {purchase_delay} trading days")
    logger.info(f"Batch Size: {batch_size}")
    logger.info(f"Use DML: {use_dml}")
    logger.info(f"Test Mode: {test_mode}")
    logger.info(f"Tickers per file: {tickers_per_file if tickers_per_file else 'unlimited (single file)'}")
    logger.info(f"Charts folder: {charts_folder}")
    logger.info(f"Output files:")
    if tickers_per_file:
        logger.info(f"  - {processed_x_file} (will be split into processedXfile*.npy)")
    else:
        logger.info(f"  - {processed_x_file}")
    logger.info(f"  - {processed_change_file}")
    logger.info(f"  - {processed_meta_file}")
    if purchase_delay > 0:
        delay_path = _build_delay_change_path(Path(processed_change_file), purchase_delay)
        logger.info(f"  - {delay_path} (delayed change)")

    # Check for corrupted files
    check_corrupted_files([processed_x_file, processed_change_file])

    # Prefetch CSVs per unique ticker if needed to avoid per-chart FMP calls
    scan_info = _parse_charts_tickers_and_date_range(
        charts_folder, raw_data_folder_path, lookback_days, future_days, max_items, logger
    )
    _ensure_csv_for_tickers(
        tickers=scan_info["tickers"],
        raw_data_folder=raw_data_folder_path,
        min_asof=scan_info["min_asof"],
        max_asof=scan_info["max_asof"],
        lookback_days=lookback_days,
        future_days=future_days,
        logger=logger,
        fetch_workers=fetch_workers,
    )

    # Build graph data
    processed_chart_names = load_processed_meta_file(Path(processed_meta_file), logger)

    graph_data = build_graph_data(
        charts_folder,
        raw_data_folder_path,
        lookback_days,
        future_days,
        max_items,
        logger,
        processed_chart_names=processed_chart_names,
    )

    if not graph_data:
        logger.error("No graph data built. Aborting.")
        return

    # Check initial memory
    logger.info("\nInitial system check:")
    check_memory_usage()

    # Estimate memory requirements
    estimated_memory_per_chart_mb = 0.5  # Conservative estimate
    total_charts = len(graph_data)
    estimated_total_memory_gb = (total_charts * estimated_memory_per_chart_mb) / 1024
    logger.info(f"Estimated memory for {total_charts:,} charts: {estimated_total_memory_gb:.1f}GB")

    if estimated_total_memory_gb > 8:  # More than 8GB estimated
        logger.warning("⚠️  WARNING: This will likely use more than 8GB of memory!")
        logger.warning("Consider reducing the number of charts or using a smaller batch size")

    # Choose transformer
    if use_dml:
        logger.info("Using DirectML transformer...")
        transformer = chartDataTransformersDML
    else:
        logger.info("Using OPTIMIZED transformer...")
        transformer = chartDataTransformersOptimized

    # Process charts
    start_time = datetime.now()
    logger.info(f"\nProcessing started at {start_time.strftime('%H:%M:%S')}")

    try:
        transformer(
            lookbackDays=lookback_days,
            futureDays=future_days,
            graphData=graph_data,
            chartsFolderPath=str(charts_folder),
            fileExtension=".png",
            processedXFile=processed_x_file,
            processedChangeFile=processed_change_file,
            processedMetaFile=processed_meta_file,
            maxWorkers=max_workers,
            threshold=threshold,
            batchSize=batch_size,
            testMode=test_mode,
            progress_callback=progress_callback,
            flushEveryBatches=1,  # Save after each batch
            tickersPerFile=tickers_per_file,
        )

        if purchase_delay > 0:
            generate_delayed_change_file(
                processed_meta_file=Path(processed_meta_file),
                raw_data_folder=raw_data_folder_path,
                purchase_delay=purchase_delay,
                future_days=future_days,
                processed_change_file=Path(processed_change_file),
                processed_x_file=Path(processed_x_file),
                logger=logger,
        )

        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        logger.info("\n✅ Processing completed!")
        logger.info(f"Duration: {duration:.2f} seconds")

    except TimeoutRestartException:
        # Let timeout exceptions propagate to main() for auto-restart
        logger.warning("⏱️  Save operation timeout detected, will restart...")
        raise

    except Exception as e:
        logger.error(f"\n❌ Error during processing: {e}")
        import traceback

        traceback.print_exc()
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Process existing chart PNG files and generate processedX.npy and processedChange.npy files."
    )
    parser.add_argument(
        "--project",
        default="basic5D-5",
        help="ML chart project name (default: basic5D-5).",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=5,
        help="Number of lookback days (default: 5).",
    )
    parser.add_argument(
        "--future-days",
        type=int,
        default=5,
        help="Number of future days (default: 5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="Batch size for processing (default: 1000).",
    )
    parser.add_argument(
        "--use-dml",
        action="store_true",
        help="Use DirectML transformer instead of optimized transformer.",
    )
    parser.add_argument(
        "--test-mode",
        action="store_true",
        help="Use test mode (saves to *-test.npy files).",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="Maximum number of charts to process (default: all).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=60,
        help="Maximum worker count for processing (default: 60; Windows is limited to ~60).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Threshold for filtering charts (default: 0.0).",
    )
    parser.add_argument(
        "--fetch-workers",
        type=int,
        default=30,
        help="Number of parallel workers for FMP CSV prefetch (default: 30).",
    )
    parser.add_argument(
        "--purchase-delay",
        type=int,
        default=0,
        help="Trading-day delay before measuring change. 0 keeps current behavior.",
    )
    parser.add_argument(
        "--tickers-per-file",
        type=int,
        default=None,
        help="Maximum number of tickers per processedX file. If None, uses single processedX.npy file. If set (e.g., 50), splits into processedXfile1.npy, processedXfile2.npy, etc.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console log level.",
    )
    
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logger = logging.getLogger("process_charts")

    # Clamp process-based workers on Windows due to OS limits (~61)
    if os.name == "nt" and (args.max_workers is None or args.max_workers > 60):
        logging.info("Windows detected: clamping --max-workers from %s to 60", args.max_workers)
        args.max_workers = 60

    # Auto-restart loop for timeout recovery
    restart_delay = 10  # seconds to wait before restarting
    attempt = 0
    
    while True:
        attempt += 1
        try:
            logger.info(f"Starting processing (attempt {attempt})")
            process_charts(
                project_name=args.project,
                lookback_days=args.lookback_days,
                future_days=args.future_days,
                batch_size=args.batch_size,
                use_dml=args.use_dml,
                test_mode=args.test_mode,
                max_items=args.max_items,
                max_workers=args.max_workers,
                threshold=args.threshold,
                purchase_delay=args.purchase_delay,
                fetch_workers=args.fetch_workers,
                tickers_per_file=args.tickers_per_file,
            )
            # If we get here, processing completed successfully
            logger.info("✅ Processing completed successfully. Exiting.")
            break
            
        except TimeoutRestartException as e:
            logger.warning(f"⏱️  Timeout detected: {e}")
            logger.info(f"🔄 Auto-restarting in {restart_delay} seconds...")
            time.sleep(restart_delay)
            # Continue the loop to restart
            
        except Exception as e:
            # For other exceptions, log and exit (don't auto-restart)
            logger.error(f"❌ Fatal error during processing: {e}")
            import traceback
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
