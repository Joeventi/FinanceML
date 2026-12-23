"""
Generate Jiang–Kelly–Xiu paper-faithful charts into a separate paperCharts/ folder.

Does NOT touch the existing mplfinance charts/ corpus.

Example:
  python app/scripts/generate_paper_charts.py \\
      --project basic5D-5 --lookback-days 5 --max-charts 100000 --workers 16
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))

from commonPyLib.helpers.file import AppFolderPath  # noqa: E402
from commonPyLib.mlChart.createOnePaperChart import (  # noqa: E402
    compute_window_moving_average,
    createOnePaperChart,
    paper_image_size,
    render_paper_ohlc_image,
)

logger = logging.getLogger("generate_paper_charts")


def _parse_chart_stem(stem: str) -> Optional[Tuple[str, str]]:
    """Return (ticker, asof_date) from ticker_initial_asof_prediction, else None."""
    parts = stem.split("_")
    if len(parts) < 4:
        return None
    return parts[0], parts[2]


def _load_names_from_processed_meta(processed_dir: Path, limit: Optional[int] = None) -> List[str]:
    """Load chart stems from shard metas until we have enough for sampling."""
    names: List[str] = []
    seen = set()
    target = None if limit is None else max(limit * 3, limit + 50_000)
    meta_files = sorted(
        p for p in processed_dir.glob("processedMeta*.json") if p.name != "processedMeta.json"
    )
    for mf in meta_files:
        logger.info("Reading %s ...", mf.name)
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Could not read %s: %s", mf, e)
            continue
        entries = data if isinstance(data, list) else data.get("entries", [])
        for entry in entries:
            fn = entry.get("fileName") if isinstance(entry, dict) else (entry if isinstance(entry, str) else None)
            if not fn:
                continue
            fn = str(fn).strip()
            if fn in seen:
                continue
            seen.add(fn)
            names.append(fn)
            if target is not None and len(names) >= target:
                return names
    return names


def _load_names_from_charts(charts_dir: Path, limit: Optional[int] = None) -> List[str]:
    names: List[str] = []
    for p in charts_dir.glob("*.png"):
        names.append(p.stem)
        if limit is not None and len(names) >= (limit * 3):
            break
    return names


def _load_tickers_file(path: Path) -> List[str]:
    text = path.read_text(encoding="utf-8")
    raw = []
    for part in text.replace("\n", ",").replace(" ", ",").split(","):
        t = part.strip().upper()
        if t:
            raw.append(t)
    # preserve order, unique
    seen = set()
    out: List[str] = []
    for t in raw:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _enumerate_csv_stems(
    raw_dir: Path,
    tickers: List[str],
    lookback_days: int,
    future_days: int,
    seed: int,
    max_stems: Optional[int] = None,
) -> List[str]:
    """Build chart stems by sliding windows over each ticker CSV."""
    rng = random.Random(seed)
    stems: List[str] = []
    for i, ticker in enumerate(tickers):
        df = _load_ticker_df(raw_dir, ticker)
        if df is None or len(df) < lookback_days + future_days:
            continue
        dates = df["tradingDate"].dt.strftime("%Y-%m-%d").tolist()
        last = len(df) - future_days
        for end in range(lookback_days - 1, last):
            start = end - lookback_days + 1
            stem = f"{ticker}_{dates[start]}_{dates[end]}_{dates[end + future_days]}"
            stems.append(stem)
        if (i + 1) % 50 == 0:
            logger.info(
                "Enumerated %d/%d tickers → %s stems",
                i + 1,
                len(tickers),
                f"{len(stems):,}",
            )
    logger.info("Total stems before shuffle: %s", f"{len(stems):,}")
    rng.shuffle(stems)
    if max_stems is not None and len(stems) > max_stems:
        stems = stems[:max_stems]
    return stems


def _existing_stems(out_dir: Path) -> set:
    return {p.name[:-4] for p in os.scandir(out_dir) if p.name.endswith(".png")}


def _load_ticker_df(raw_dir: Path, ticker: str) -> Optional[pd.DataFrame]:
    for name in (f"{ticker}_temp.csv", f"{ticker}.csv"):
        path = raw_dir / name
        if path.is_file():
            df = pd.read_csv(path)
            if "tradingDate" not in df.columns:
                return None
            df["tradingDate"] = pd.to_datetime(df["tradingDate"])
            df = df.sort_values("tradingDate").reset_index(drop=True)
            return df
    return None


def _build_window_from_df(
    df: pd.DataFrame,
    asof_date: str,
    lookback_days: int,
) -> Optional[Dict[str, List[float]]]:
    asof_ts = pd.to_datetime(asof_date)
    idx_list = df.index[df["tradingDate"] == asof_ts].tolist()
    if not idx_list:
        # nearest prior trading day
        prior = df.index[df["tradingDate"] <= asof_ts].tolist()
        if not prior:
            return None
        idx = prior[-1]
    else:
        idx = idx_list[0]

    # Need lookback_days bars ending at idx, plus lookback_days history for full MA.
    start = idx - lookback_days + 1
    ma_start = idx - (2 * lookback_days) + 1
    if start < 0:
        return None
    ma_start = max(0, ma_start)

    needed = ["open", "high", "low", "close", "volume"]
    for col in needed:
        if col not in df.columns:
            return None

    hist = df.loc[ma_start:idx]
    closes_hist = hist["close"].astype(float).tolist()
    ma_hist = compute_window_moving_average(closes_hist, lookback_days)

    win = df.loc[start:idx]
    if len(win) != lookback_days:
        return None

    # MA aligned to window = last lookback_days of ma_hist
    ma_win = ma_hist[-lookback_days:]
    return {
        "opens": win["open"].astype(float).tolist(),
        "highs": win["high"].astype(float).tolist(),
        "lows": win["low"].astype(float).tolist(),
        "closes": win["close"].astype(float).tolist(),
        "volumes": win["volume"].astype(float).tolist(),
        "movingAverages": [float(x) if np.isfinite(x) else float("nan") for x in ma_win],
    }


# --- worker state (set once per process) ---
_WORKER: Dict = {}


def _worker_init(raw_dir: str, out_dir: str, lookback_days: int) -> None:
    _WORKER["raw_dir"] = Path(raw_dir)
    _WORKER["out_dir"] = Path(out_dir)
    _WORKER["lookback_days"] = lookback_days
    _WORKER["df_cache"]: Dict[str, Optional[pd.DataFrame]] = {}


def _get_df(ticker: str) -> Optional[pd.DataFrame]:
    cache = _WORKER["df_cache"]
    if ticker not in cache:
        cache[ticker] = _load_ticker_df(_WORKER["raw_dir"], ticker)
    return cache[ticker]


def _process_one(stem: str) -> Tuple[str, str]:
    """Returns (status, stem) where status in ok|skip|exists|error."""
    try:
        out_png = _WORKER["out_dir"] / f"{stem}.png"
        if out_png.is_file():
            return "exists", stem
        parsed = _parse_chart_stem(stem)
        if parsed is None:
            return "skip", stem
        ticker, asof = parsed
        df = _get_df(ticker)
        if df is None:
            return "skip", stem
        win = _build_window_from_df(df, asof, _WORKER["lookback_days"])
        if win is None:
            return "skip", stem
        createOnePaperChart(
            opens=win["opens"],
            highs=win["highs"],
            lows=win["lows"],
            closes=win["closes"],
            volumes=win["volumes"],
            movingAverages=win["movingAverages"],
            lookbackDays=_WORKER["lookback_days"],
            folderPath=str(_WORKER["out_dir"]),
            fileName=stem,
        )
        return "ok", stem
    except Exception as e:
        return f"error:{e}", stem


def main() -> None:
    p = argparse.ArgumentParser(description="Generate paper-faithful charts into paperCharts/")
    p.add_argument("--project", default="basic5D-5")
    p.add_argument("--lookback-days", type=int, default=5, choices=[5, 20, 60])
    p.add_argument("--future-days", type=int, default=5, help="Used for stem prediction date (csv source)")
    p.add_argument("--max-charts", type=int, default=100_000, help="Target total PNGs in out dir")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--source",
        choices=["meta", "charts", "csv"],
        default="meta",
        help="meta/charts = sample existing names; csv = slide windows over ticker CSVs",
    )
    p.add_argument(
        "--tickers-file",
        default=None,
        help="Optional ticker whitelist (comma/newline separated), e.g. app/scripts/sp500.txt",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help="Override output folder (default: <project>/paperCharts)",
    )
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    paths = AppFolderPath.getMLChartProjectFolderPath(args.project)
    project_dir = paths[0]
    charts_folder = Path(paths[1])
    raw_dir = Path(paths[3])
    processed_dir = Path(project_dir) / "processedFiles"

    out_dir = Path(args.out_dir) if args.out_dir else Path(project_dir) / "paperCharts"
    out_dir.mkdir(parents=True, exist_ok=True)

    h, w = paper_image_size(args.lookback_days)
    logger.info("Paper image size for lookback=%d: %dx%d", args.lookback_days, h, w)
    logger.info("Output: %s", out_dir)
    logger.info("Raw CSV dir: %s", raw_dir)

    tickers_filter: Optional[set] = None
    tickers_list: Optional[List[str]] = None
    if args.tickers_file:
        tickers_list = _load_tickers_file(Path(args.tickers_file))
        tickers_filter = set(tickers_list)
        logger.info("Ticker whitelist: %d from %s", len(tickers_list), args.tickers_file)

    logger.info("Scanning existing paperCharts ...")
    existing = _existing_stems(out_dir)
    logger.info("Already have %s paper charts", f"{len(existing):,}")

    need = max(0, args.max_charts - len(existing))
    if need == 0:
        logger.info("Already have >= %s paper charts; nothing to do", f"{args.max_charts:,}")
        candidates: List[str] = []
    elif args.source == "csv":
        if not tickers_list:
            # all tickers with CSVs
            tickers_list = sorted(
                {
                    p.name[: -len("_temp.csv")].upper()
                    for p in raw_dir.glob("*_temp.csv")
                }
            )
        logger.info(
            "Enumerating CSV windows for %d tickers (lookback=%d future=%d) ...",
            len(tickers_list),
            args.lookback_days,
            args.future_days,
        )
        # Over-generate candidates so skips/exists still reach `need`
        candidates = _enumerate_csv_stems(
            raw_dir=raw_dir,
            tickers=tickers_list,
            lookback_days=args.lookback_days,
            future_days=args.future_days,
            seed=args.seed,
            max_stems=need + 200_000,
        )
        logger.info("CSV candidate stems: %s", f"{len(candidates):,}")
    else:
        if args.source == "meta":
            logger.info("Loading chart names from %s ...", processed_dir)
            pool = _load_names_from_processed_meta(processed_dir, limit=max(need, args.max_charts))
        else:
            logger.info("Loading chart names from %s ...", charts_folder)
            pool = _load_names_from_charts(charts_folder, limit=max(need, args.max_charts))

        pool = [n for n in pool if _parse_chart_stem(n) is not None]
        if tickers_filter is not None:
            pool = [n for n in pool if n.split("_", 1)[0].upper() in tickers_filter]
        logger.info("Name pool size: %s", f"{len(pool):,}")
        if not pool:
            raise SystemExit("No chart names found to sample from")

        rng = random.Random(args.seed)
        rng.shuffle(pool)
        candidates = pool[: min(len(pool), max(need * 2, need + 50_000))]
        logger.info("Candidates after shuffle: %s (need %s)", f"{len(candidates):,}", f"{need:,}")

    t0 = time.time()
    ok = skip = exists = err = 0
    if need > 0:
        todo = [s for s in candidates if s not in existing]
        logger.info("Need %s new charts; todo pool %s", f"{need:,}", f"{len(todo):,}")
        if not todo:
            raise SystemExit("No remaining candidates after excluding existing charts")

        with ProcessPoolExecutor(
            max_workers=max(1, args.workers),
            initializer=_worker_init,
            initargs=(str(raw_dir), str(out_dir), args.lookback_days),
        ) as ex:
            inflight = {}
            it = iter(todo)
            for _ in range(min(len(todo), max(args.workers * 8, 128))):
                try:
                    stem = next(it)
                except StopIteration:
                    break
                inflight[ex.submit(_process_one, stem)] = stem

            while inflight and ok < need:
                done = next(as_completed(list(inflight.keys())))
                inflight.pop(done, None)
                status, _stem = done.result()
                if status == "ok":
                    ok += 1
                elif status == "exists":
                    exists += 1
                elif status == "skip":
                    skip += 1
                else:
                    err += 1
                    if err <= 10:
                        logger.warning("%s", status)

                finished = ok + skip + exists + err
                if finished % 10000 == 0 or ok % 10000 == 0:
                    elapsed = time.time() - t0
                    rate = ok / elapsed if elapsed > 0 else 0
                    logger.info(
                        "progress ok=%s/%s skip=%s exists=%s err=%s (%.0f charts/s)",
                        f"{ok:,}",
                        f"{need:,}",
                        f"{skip:,}",
                        f"{exists:,}",
                        f"{err:,}",
                        rate,
                    )

                while ok < need and len(inflight) < max(args.workers * 8, 128):
                    try:
                        stem = next(it)
                    except StopIteration:
                        break
                    inflight[ex.submit(_process_one, stem)] = stem

            for fut in list(inflight.keys()):
                fut.cancel()

    logger.info("Recounting output folder ...")
    total_png = len(_existing_stems(out_dir))
    elapsed = time.time() - t0
    meta = {
        "project": args.project,
        "lookback_days": args.lookback_days,
        "future_days": args.future_days,
        "image_height": h,
        "image_width": w,
        "max_charts_requested": args.max_charts,
        "ok_new": ok,
        "skipped": skip,
        "already_existed": exists,
        "errors": err,
        "total_png_in_folder": total_png,
        "elapsed_sec": round(elapsed, 2),
        "seed": args.seed,
        "source": args.source,
        "tickers_file": args.tickers_file,
        "ticker_count": len(tickers_list) if tickers_list else None,
        "out_dir": str(out_dir),
        "method": "jiang_kelly_xiu_pixel_painter",
        "notes": "Separate from mplfinance charts/; exact 3px/day OHLC + MA + volume 4/5-1/5",
    }
    meta_path = out_dir / "paperCharts.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Wrote %s", meta_path)
    logger.info(
        "DONE new=%s total_in_folder=%s elapsed=%.1fs",
        f"{ok:,}",
        f"{total_png:,}",
        elapsed,
    )


if __name__ == "__main__":
    main()
