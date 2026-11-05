#!/usr/bin/env python3
"""
Run process_charts_updated.py in chunks against a scan-once worklist.

Once at startup this script:
  1. Scans the charts folder for PNG stems
  2. Loads already-processed names from shards
  3. Writes remaining charts to a worklist file
  4. Prefetches ticker CSVs for the whole remaining set

Each chunk then runs process_charts_updated.py with --chart-list / --offset / --limit
and --skip-csv-fetch, so children never re-scan millions of PNGs.

Usage:
    python app/scripts/process_charts_chunked.py --project basic5D-5 --chunk-size 100000
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

SCRIPT_PATH = Path(__file__).resolve()
APP_DIR = SCRIPT_PATH.parents[1]
REPO_ROOT = APP_DIR.parent
PROCESS_SCRIPT = SCRIPT_PATH.parent / "process_charts_updated.py"
DEFAULT_LOG = APP_DIR / "files" / "temp" / "process_charts_chunked.log"
DEFAULT_STATE = APP_DIR / "files" / "temp" / "process_charts_chunked_state.json"
DEFAULT_WORKLIST = APP_DIR / "files" / "temp" / "remaining_charts_worklist.txt"

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH.parent))

from commonPyLib.helpers.file import AppFolderPath  # noqa: E402
from src.mlResolver.processedShards import (  # noqa: E402
    load_all_chart_names,
    processed_files_dir,
    total_processed_count,
    discover_shards,
)
import process_charts_updated as pcu  # noqa: E402


def count_processed_entries(project_folder: Path) -> int:
    pdir = processed_files_dir(project_folder)
    if discover_shards(pdir):
        return total_processed_count(pdir)
    return 0


def append_log(log_path: Path, message: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {message}\n"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line)
    print(line, end="", flush=True)


def save_state(state_path: Path, payload: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def build_worklist(
    charts_folder: Path,
    processed_dir: Path,
    worklist_path: Path,
    log_path: Path,
) -> tuple[int, int, int]:
    """Scan PNGs once, subtract processed names, write remaining stems. Returns (png, done, remaining)."""
    append_log(log_path, f"Scanning PNGs in {charts_folder} ...")
    t0 = time.time()
    png_names: list[str] = []
    for p in charts_folder.glob("*.png"):
        png_names.append(p.stem)
    png_count = len(png_names)
    append_log(
        log_path,
        f"PNG scan done: {png_count:,} charts in {time.time() - t0:.1f}s",
    )

    append_log(log_path, f"Loading processed names from {processed_dir} ...")
    t1 = time.time()
    done_names = load_all_chart_names(processed_dir) if processed_dir.exists() else set()
    append_log(
        log_path,
        f"Loaded {len(done_names):,} processed names in {time.time() - t1:.1f}s",
    )

    done_count = len(done_names)
    remaining = [n for n in png_names if n not in done_names]
    # Chart stems must be ticker_initial_asof_prediction (4+ parts). Shortnames are junk.
    valid_remaining = [n for n in remaining if len(n.split("_")) >= 4]
    skipped_short = len(remaining) - len(valid_remaining)
    # Free the big sets before writing
    del png_names
    del done_names
    del remaining

    worklist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(worklist_path, "w", encoding="utf-8") as f:
        for name in valid_remaining:
            f.write(name)
            f.write("\n")

    append_log(
        log_path,
        f"Worklist written: {worklist_path} ({len(valid_remaining):,} remaining of {png_count:,}; "
        f"excluded {skipped_short:,} shortname stems)",
    )
    return png_count, done_count, len(valid_remaining)


def prefetch_csvs_for_worklist(
    worklist_path: Path,
    raw_data_folder: Path,
    lookback_days: int,
    future_days: int,
    fetch_workers: int,
    log_path: Path,
) -> None:
    """One-shot CSV prefetch for every ticker appearing in the worklist."""
    append_log(log_path, "Prefetching ticker CSVs for worklist (once) ...")
    # Stream names to avoid holding a second full copy if the list is huge
    names: list[str] = []
    with open(worklist_path, "r", encoding="utf-8") as f:
        for line in f:
            name = line.strip()
            if name:
                names.append(name)

    scan_info = pcu._tickers_and_dates_from_names(names)
    append_log(
        log_path,
        f"Worklist covers {len(scan_info['tickers']):,} tickers, "
        f"as-of {scan_info['min_asof']} → {scan_info['max_asof']}",
    )
    logger = logging.getLogger("process_charts_chunked.prefetch")
    if not logger.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )
    pcu._ensure_csv_for_tickers(
        tickers=scan_info["tickers"],
        raw_data_folder=raw_data_folder,
        min_asof=scan_info["min_asof"],
        max_asof=scan_info["max_asof"],
        lookback_days=lookback_days,
        future_days=future_days,
        logger=logger,
        fetch_workers=fetch_workers,
    )
    append_log(log_path, "CSV prefetch complete.")


def run_one_chunk(
    chunk_size: int,
    project: str,
    lookback_days: int,
    future_days: int,
    batch_size: int,
    use_dml: bool,
    max_workers: int,
    threshold: float,
    fetch_workers: int,
    purchase_delay: int,
    ticker_list: Optional[str],
    log_level: str,
    chart_list: Path,
    chart_list_offset: int,
) -> int:
    cmd = [
        sys.executable,
        "-u",
        str(PROCESS_SCRIPT),
        "--project",
        project,
        "--lookback-days",
        str(lookback_days),
        "--future-days",
        str(future_days),
        "--batch-size",
        str(batch_size),
        "--max-workers",
        str(max_workers),
        "--threshold",
        str(threshold),
        "--fetch-workers",
        str(fetch_workers),
        "--purchase-delay",
        str(purchase_delay),
        "--chart-list",
        str(chart_list),
        "--chart-list-offset",
        str(chart_list_offset),
        "--chart-list-limit",
        str(chunk_size),
        "--skip-csv-fetch",
        "--log-level",
        log_level,
    ]
    if use_dml:
        cmd.append("--use-dml")
    if ticker_list:
        cmd.extend(["--ticker-list", ticker_list])

    result = subprocess.run(cmd, cwd=str(REPO_ROOT))
    return result.returncode


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Process charts in chunks against a scan-once worklist."
    )
    parser.add_argument("--project", default="basic5D-5")
    parser.add_argument("--chunk-size", type=int, default=100000, help="Charts per chunk")
    parser.add_argument("--max-chunks", type=int, default=0, help="Stop after N chunks (0 = unlimited)")
    parser.add_argument("--max-retries", type=int, default=3, help="Retries per chunk when rc!=0 and added=0")
    parser.add_argument("--sleep-sec", type=int, default=5, help="Pause between chunks/retries")
    parser.add_argument("--lookback-days", type=int, default=5)
    parser.add_argument("--future-days", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--use-dml", action="store_true")
    parser.add_argument("--max-workers", type=int, default=60)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--fetch-workers", type=int, default=30)
    parser.add_argument("--purchase-delay", type=int, default=0)
    parser.add_argument("--ticker-list", type=str, default=None)
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop the whole run if a chunk exits non-zero (default: continue when progress was made)",
    )
    parser.add_argument(
        "--rebuild-worklist",
        action="store_true",
        help="Force rebuild of the worklist even if the file already exists",
    )
    parser.add_argument(
        "--skip-csv-prefetch",
        action="store_true",
        help="Skip the one-shot CSV prefetch (use if CSVs are already staged)",
    )
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--log-file", type=str, default=str(DEFAULT_LOG))
    parser.add_argument("--state-file", type=str, default=str(DEFAULT_STATE))
    parser.add_argument("--worklist-file", type=str, default=str(DEFAULT_WORKLIST))
    args = parser.parse_args()

    log_path = Path(args.log_file)
    state_path = Path(args.state_file)
    worklist_path = Path(args.worklist_file)

    (
        project_folder_path,
        charts_folder_path,
        _,
        raw_data_folder,
        _,
        _,
    ) = AppFolderPath.getMLChartProjectFolderPath(args.project)

    project_folder = Path(project_folder_path)
    charts_folder = Path(charts_folder_path)
    processed_dir = processed_files_dir(project_folder)
    raw_data_folder_path = Path(raw_data_folder)

    append_log(log_path, f"Starting scan-once chunked processing for {args.project}")
    append_log(
        log_path,
        f"chunk_size={args.chunk_size:,} max_chunks={args.max_chunks or 'unlimited'}",
    )
    append_log(log_path, f"processed dir: {processed_dir}")
    append_log(log_path, f"worklist: {worklist_path}")

    # ---- one-time worklist + CSV prefetch ----
    if args.rebuild_worklist or not worklist_path.is_file():
        png_count, done_count, remaining_count = build_worklist(
            charts_folder, processed_dir, worklist_path, log_path
        )
    else:
        remaining_count = sum(1 for line in open(worklist_path, encoding="utf-8") if line.strip())
        png_count = remaining_count  # unknown without rescan; logged as worklist size
        done_count = count_processed_entries(project_folder)
        append_log(
            log_path,
            f"Reusing existing worklist ({remaining_count:,} entries). "
            f"Pass --rebuild-worklist to rescan.",
        )

    if remaining_count <= 0:
        append_log(log_path, "No remaining charts. All caught up.")
        return

    if not args.skip_csv_prefetch:
        prefetch_csvs_for_worklist(
            worklist_path=worklist_path,
            raw_data_folder=raw_data_folder_path,
            lookback_days=args.lookback_days,
            future_days=args.future_days,
            fetch_workers=args.fetch_workers,
            log_path=log_path,
        )
    else:
        append_log(log_path, "Skipping one-shot CSV prefetch (--skip-csv-prefetch).")

    # ---- chunk loop over worklist offsets ----
    chunk_num = 0
    total_added = 0
    start_count = count_processed_entries(project_folder)
    offset = 0

    while offset < remaining_count:
        chunk_num += 1
        if args.max_chunks and chunk_num > args.max_chunks:
            append_log(log_path, f"Reached max_chunks={args.max_chunks}. Stopping.")
            break

        before = count_processed_entries(project_folder)
        slice_end = min(offset + args.chunk_size, remaining_count)
        append_log(
            log_path,
            f"Chunk {chunk_num} starting | offset={offset:,}..{slice_end:,} "
            f"of worklist={remaining_count:,} | processed={before:,}",
        )

        retries = 0
        while True:
            rc = run_one_chunk(
                chunk_size=args.chunk_size,
                project=args.project,
                lookback_days=args.lookback_days,
                future_days=args.future_days,
                batch_size=args.batch_size,
                use_dml=args.use_dml,
                max_workers=args.max_workers,
                threshold=args.threshold,
                fetch_workers=args.fetch_workers,
                purchase_delay=args.purchase_delay,
                ticker_list=args.ticker_list,
                log_level=args.log_level,
                chart_list=worklist_path,
                chart_list_offset=offset,
            )

            after = count_processed_entries(project_folder)
            added = after - before
            total_added += max(0, added)

            append_log(
                log_path,
                f"Chunk {chunk_num} done | rc={rc} added={added:,} total_processed={after:,}",
            )

            save_state(
                state_path,
                {
                    "project": args.project,
                    "mode": "scan_once_worklist",
                    "chunk_size": args.chunk_size,
                    "chunks_completed": chunk_num,
                    "worklist_offset": offset,
                    "worklist_remaining_at_start": remaining_count,
                    "processed_count": after,
                    "png_count_at_start": png_count,
                    "total_added_this_run": total_added,
                    "last_chunk_added": added,
                    "last_return_code": rc,
                    "worklist_file": str(worklist_path),
                    "shards": discover_shards(processed_dir),
                    "updated_at": datetime.now().isoformat(),
                },
            )

            if rc == 0:
                break

            if added > 0 and not args.stop_on_error:
                append_log(
                    log_path,
                    f"Chunk {chunk_num} exited rc={rc} but added {added:,}; continuing.",
                )
                break

            retries += 1
            if retries <= args.max_retries:
                append_log(
                    log_path,
                    f"Chunk {chunk_num} failed with rc={rc} and added=0; "
                    f"retry {retries}/{args.max_retries} in {args.sleep_sec}s.",
                )
                time.sleep(args.sleep_sec)
                before = count_processed_entries(project_folder)
                continue

            append_log(
                log_path,
                f"Chunk failed with exit code {rc} after {retries} retries. Stopping.",
            )
            raise SystemExit(rc)

        # Advance past this slice even if some charts were skipped (no data / poison).
        # Otherwise a slice full of unprocessable charts would loop forever.
        offset = slice_end

        if args.sleep_sec > 0:
            time.sleep(args.sleep_sec)

    append_log(
        log_path,
        f"Finished | started={start_count:,} ended={count_processed_entries(project_folder):,} "
        f"added={total_added:,}",
    )


if __name__ == "__main__":
    main()
