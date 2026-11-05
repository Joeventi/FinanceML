#!/usr/bin/env python3
"""
Batch wrapper for generate_charts.py that processes tickers in smaller chunks.

This script splits a large list of tickers into batches and runs generate_charts.py
for each batch. This helps avoid ProcessPoolExecutor pickling issues with large datasets.

Example usage:
    python app/scripts/generate_charts_batch.py \
        --tickers-file tickers.txt \
        --batch-size 10 \
        --start-date 2010-01-01 \
        --end-date 2025-01-01
"""

from __future__ import annotations

import argparse
import logging
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Sequence

# Import the ticker collection logic from generate_charts
SCRIPT_PATH = Path(__file__).resolve()
APP_DIR = SCRIPT_PATH.parents[1]  # .../app
REPO_ROOT = APP_DIR.parent

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Import ticker collection functions directly
def _tokenize_tickers(text: str) -> List[str]:
    """Tokenize ticker string, handling commas and quotes."""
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
    """Collect tickers from command line arg and/or file."""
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


def chunk_list(items: List[str], chunk_size: int) -> List[List[str]]:
    """Split a list into chunks of specified size."""
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def run_chart_generation(
    tickers: List[str],
    batch_num: int,
    total_batches: int,
    base_args: argparse.Namespace,
    script_path: Path,
) -> bool:
    """Run generate_charts.py for a batch of tickers."""
    logger = logging.getLogger("batch")
    ticker_str = ",".join(tickers)
    
    logger.info(
        f"Batch {batch_num}/{total_batches}: Processing {len(tickers)} tickers: {', '.join(tickers[:5])}"
        + (f" ... (+{len(tickers)-5} more)" if len(tickers) > 5 else "")
    )
    
    # Build command
    # Create an empty temporary tickers file to prevent reading from default tickers.txt
    # when --tickers is explicitly provided
    import tempfile
    temp_tickers_file = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt')
    temp_tickers_file.write("")  # Empty file
    temp_tickers_file.close()
    temp_tickers_path = Path(temp_tickers_file.name)
    
    cmd = [
        sys.executable,
        str(script_path),
        "--tickers",
        ticker_str,
        "--tickers-file",
        str(temp_tickers_path),  # Empty file to prevent reading default
        "--project",
        base_args.project,
        "--start-date",
        base_args.start_date,
        "--end-date",
        base_args.end_date,
        "--max-workers",
        str(base_args.max_workers),
        "--fetch-workers",
        str(base_args.fetch_workers),
        "--log-level",
        base_args.log_level,
    ]
    
    if base_args.debug:
        cmd.append("--debug")
    if base_args.keep_temp:
        cmd.append("--keep-temp")
    if base_args.min_samples:
        cmd.extend(["--min-samples", str(base_args.min_samples)])
    if getattr(base_args, "lookback_days", None) is not None:
        cmd.extend(["--lookback-days", str(base_args.lookback_days)])
    
    logger.info(f"Running: {' '.join(cmd[:10])}...")  # Log first part of command
    logger.info(f"Waiting for batch {batch_num}/{total_batches} to complete (including all chart creation)...")
    
    try:
        # subprocess.run() blocks until the entire process completes, including all chart creation
        result = subprocess.run(
            cmd,
            cwd=str(APP_DIR),
            check=True,
            capture_output=False,  # Let output stream to console
        )
        # Only reaches here after the subprocess has fully completed
        logger.info(f"✓ Batch {batch_num}/{total_batches} fully completed (all charts created)")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Batch {batch_num}/{total_batches} failed with exit code {e.returncode}")
        return False
    except KeyboardInterrupt:
        logger.warning(f"Batch {batch_num}/{total_batches} interrupted by user")
        raise
    finally:
        # Clean up temporary file
        if temp_tickers_path.exists():
            temp_tickers_path.unlink(missing_ok=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch wrapper for generate_charts.py that processes tickers in chunks."
    )
    parser.add_argument(
        "--tickers",
        help="Comma-separated tickers to process. Mutually inclusive with --tickers-file.",
    )
    parser.add_argument(
        "--tickers-file",
        default=str(SCRIPT_PATH.with_name("tickers.txt")),
        help="Path to a text file containing tickers (default: tickers.txt beside the script).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Number of tickers to process per batch (default: 10).",
    )
    parser.add_argument(
        "--project",
        default="basic5D-5",
        help="ML chart project name (default: basic5D-5).",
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
        "--lookback-days",
        type=int,
        default=5,
        help="Lookback days forwarded to generate_charts.py (default: 5).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console log level.",
    )
    parser.add_argument(
        "--parallel-batches",
        type=int,
        default=1,
        help="Number of batches to run in parallel (default: 1, sequential). Use 1 for sequential processing.",
    )

    args = parser.parse_args(argv)

    if not args.tickers and not args.tickers_file:
        parser.error("Provide --tickers and/or ensure the default tickers.txt exists.")

    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logger = logging.getLogger("batch")

    # Collect all tickers
    tickers = collect_tickers(args.tickers, args.tickers_file)
    logger.info(f"Collected {len(tickers)} total tickers")

    # Split into batches
    batches = chunk_list(tickers, args.batch_size)
    total_batches = len(batches)
    logger.info(f"Split into {total_batches} batches of up to {args.batch_size} tickers each")

    # Get the generate_charts.py script path
    script_path = SCRIPT_PATH.with_name("generate_charts.py")
    if not script_path.exists():
        logger.error(f"generate_charts.py not found at {script_path}")
        sys.exit(1)

    # Process batches
    successful = 0
    failed = 0

    try:
        if args.parallel_batches > 1:
            # Parallel batch processing (not implemented yet, would need threading/process pool)
            logger.warning("Parallel batch processing not yet implemented, running sequentially")
            args.parallel_batches = 1

        # Sequential processing - each batch completes fully before starting the next
        for batch_num, batch_tickers in enumerate(batches, 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"Starting batch {batch_num}/{total_batches}")
            logger.info(f"{'='*60}")
            
            # This call blocks until the entire batch is complete (data fetching + chart creation)
            success = run_chart_generation(
                batch_tickers,
                batch_num,
                total_batches,
                args,
                script_path,
            )
            
            # Only reaches here after the previous batch has fully completed
            if success:
                successful += 1
                logger.info(f"Batch {batch_num}/{total_batches} done. Moving to next batch...")
            else:
                failed += 1
                if not args.debug:
                    logger.warning("Continuing with next batch...")
                else:
                    logger.error("Stopping due to batch failure (--debug mode)")
                    break

    except KeyboardInterrupt:
        logger.warning("\nBatch processing interrupted by user")
        sys.exit(1)

    # Summary
    logger.info(f"\n{'='*60}")
    logger.info("BATCH PROCESSING COMPLETE")
    logger.info(f"{'='*60}")
    logger.info(f"Total batches: {total_batches}")
    logger.info(f"Successful: {successful}")
    logger.info(f"Failed: {failed}")
    logger.info(f"{'='*60}")


if __name__ == "__main__":
    main()

