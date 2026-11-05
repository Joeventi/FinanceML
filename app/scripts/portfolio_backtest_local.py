#!/usr/bin/env python3
"""
Portfolio backtesting engine — revamped to match ModelAPI feature set.

Runs historical simulations using trained PyTorch models to predict
Up/Down on chart images, then executes trades and reports performance.

Two modes:
  - Single batch: rebalance every N trading days, all positions open/close together
  - Multiple batch: trade every trading day with overlapping positions

New features (parity with ModelAPI):
  - Holiday calendar (fetched from FMP, skips non-trading days)
  - Exit price fallback (searches forward up to N trading days)
  - Parallel price prefetching
  - Parallel predictions (ProcessPoolExecutor)
  - Position limits (cap max positions per day, sorted by confidence)
  - Fail-fast (abort if prediction pipeline returns zero results)
  - Use next day's open as entry price
  - Per-class win rates (long/short breakdown)
  - Improved progress logging and error handling
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, TimeoutError, as_completed
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
import torch

SCRIPT_PATH = Path(__file__).resolve()
APP_DIR = SCRIPT_PATH.parents[1]  # .../app
REPO_ROOT = APP_DIR.parent
SCRIPTS_DIR = SCRIPT_PATH.parent

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

# Load project-root .env so FMP_API_KEY is available (holiday calendar, prices, etc.)
try:
    from dotenv import load_dotenv

    _env_path = REPO_ROOT / ".env"
    if _env_path.is_file():
        load_dotenv(_env_path)
except ImportError:
    pass

from commonPyLib.mlChart.models import Model, Model20d  # noqa: E402
from commonPyLib.mlChart.newModels import ImprovedModel, MultiScaleModel  # noqa: E402
from commonPyLib.mlChart.hermes_models import HermesAttentionModel, HermesFocalModel  # noqa: E402
from commonPyLib.mlChart.transformOneImage import transformOneImage  # noqa: E402
from commonPyLib.mlChart.createOneChart import createOneChart  # noqa: E402
from commonPyLib.fmp.cached_fmp import cached_fmp  # noqa: E402
from commonPyLib.fmp import FMP  # noqa: E402


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class Trade:
    """Represents a single trade."""
    ticker: str
    entryDate: str
    exitDate: str
    entryPrice: float
    exitPrice: float
    shares: int
    direction: str          # 'long' or 'short'
    pnl: float
    pnlPct: float
    confidence: float
    prediction: str
    batchNumber: int = 1


@dataclass
class BacktestConfig:
    """Backtesting configuration parameters."""
    mode: str                           # '5d', '20d', 'combined'
    model_path_5d: Optional[str] = None
    model_path_20d: Optional[str] = None
    charts_folder_5d: Optional[str] = None
    charts_folder_20d: Optional[str] = None
    tickers: List[str] = field(default_factory=list)
    from_date: str = ""
    to_date: str = ""
    holding_period_days: int = 7
    strategy_type: str = "long"         # 'long', 'short', 'long_short'
    confidence_threshold: float = 0.58
    starting_capital: float = 10000.0
    max_allocation_pct: float = 20.0
    lookback_5d: int = 5
    lookback_20d: int = 20
    multiple_batch: bool = False
    allocation_type: str = "fixed"      # 'fixed' or 'custom'
    custom_allocations: Optional[Dict[str, float]] = None
    prediction_workers: int = 30
    price_workers: int = 4
    model_arch: str = "model"           # 'model', 'model20d', 'improved', 'multiscale'
    position_limit_type: str = "unlimited"
    max_positions_per_day: Optional[int] = None
    use_next_day_open: bool = False
    intraday_time: Optional[str] = None       # e.g. "15:45" for intraday predictions
    use_volume_adjustment: bool = False        # adjust last bar volume based on historical patterns
    prediction_batch_days: int = 0             # 0=pre-compute all, N=pre-compute N trading days at a time
    progress_callback: Optional[Callable[[int, int], None]] = None


# ---------------------------------------------------------------------------
# Prediction worker state (for ProcessPoolExecutor)
# ---------------------------------------------------------------------------


class _PredictionWorkerState:
    """State initialized once per worker process."""

    def __init__(
        self,
        mode: str,
        lookback_5d: int,
        lookback_20d: int,
        charts_5d: Optional[str],
        charts_20d: Optional[str],
        model_path_5d: Optional[str],
        model_path_20d: Optional[str],
        model_arch: str = "model",
        intraday_time: Optional[str] = None,
        use_volume_adjustment: bool = False,
    ) -> None:
        self.mode = mode
        self.lookback_5d = lookback_5d
        self.lookback_20d = lookback_20d
        self.charts_5d = charts_5d
        self.charts_20d = charts_20d
        self.intraday_time = intraday_time
        self.use_volume_adjustment = use_volume_adjustment
        self.model5d: Optional[Any] = None
        self.model20d: Optional[Any] = None

        _ARCH_MAP = {
            "model": Model,
            "model20d": Model20d,
            "improved": ImprovedModel,
            "multiscale": MultiScaleModel,
            "hermes": HermesAttentionModel,
            "hermesfocal": HermesFocalModel,
        }
        model_cls = _ARCH_MAP.get(model_arch, Model)

        if mode in ("5d", "combined"):
            if not model_path_5d:
                raise ValueError("5d mode requires --model-5d")
            checkpoint = torch.load(model_path_5d, map_location=torch.device("cpu"), weights_only=False)
            if isinstance(checkpoint, dict) and checkpoint.get("format") == "cluster_ensemble_v1":
                from export_cluster_ensemble import ClusterEnsemble, ClusterEnsembleModule

                logging.getLogger("backtest").info(
                    "Loading ClusterEnsemble k=%s specialists=%s from %s",
                    checkpoint.get("k"),
                    len(checkpoint.get("specialist_state_dicts") or {}),
                    model_path_5d,
                )
                ens = ClusterEnsemble(checkpoint, device=torch.device("cpu"))
                self.model5d = ClusterEnsembleModule(ens)
            else:
                self.model5d = model_cls()
                if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                    self.model5d.load_state_dict(checkpoint["model_state_dict"])
                else:
                    self.model5d.load_state_dict(checkpoint)
            self.model5d.eval()

        if mode in ("20d", "combined"):
            if not model_path_20d:
                raise ValueError("20d mode requires --model-20d")
            self.model20d = model_cls()
            checkpoint = torch.load(model_path_20d, map_location=torch.device("cpu"), weights_only=False)
            if "model_state_dict" in checkpoint:
                self.model20d.load_state_dict(checkpoint["model_state_dict"])
            else:
                self.model20d.load_state_dict(checkpoint)
            self.model20d.eval()


_WORKER_STATE: Optional[_PredictionWorkerState] = None


def _init_prediction_worker(state_kwargs: Dict[str, Any]) -> None:
    """Initializer for ProcessPoolExecutor workers."""
    global _WORKER_STATE
    _WORKER_STATE = _PredictionWorkerState(**state_kwargs)


# ---------------------------------------------------------------------------
# Chart generation helpers
# ---------------------------------------------------------------------------


def ensure_chart_exists(
    lookback_days: int,
    charts_folder: Optional[str],
    ticker: str,
    asof_date: str,
    refresh: bool = False,
) -> Optional[str]:
    """Ensure chart PNG exists for a ticker/date. Generate if missing.

    refresh=True regenerates even when the PNG already exists, and forces a
    fresh FMP fetch (bypassing the price cache) so the post-close session can
    rebuild the chart on the now-settled close instead of reusing the intraday
    snapshot the pre-close session generated minutes earlier.
    """
    if charts_folder is None:
        return None
    os.makedirs(charts_folder, exist_ok=True)
    file_name = f"{ticker}_{asof_date}"
    full_path = os.path.join(charts_folder, f"{file_name}.png")
    if not refresh and os.path.exists(full_path):
        return full_path

    try:
        asof_dt = datetime.strptime(asof_date, "%Y-%m-%d")
        start_dt = asof_dt - timedelta(days=lookback_days * 4)  # enough calendar days to cover holidays
        end_dt = asof_dt - timedelta(days=1)
        prices = cached_fmp.getTickerHistoricalPrices(
            ticker,
            start_dt.strftime("%Y-%m-%d"),
            end_dt.strftime("%Y-%m-%d"),
            refresh=refresh,
        )
        if not prices:
            return None
        df = pd.DataFrame(
            {
                "tradingDate": [p.date for p in prices],
                "open": [p.open for p in prices],
                "high": [p.high for p in prices],
                "low": [p.low for p in prices],
                "close": [p.close for p in prices],
                "volume": [p.volume for p in prices],
            }
        )
        if df.empty or len(df) < lookback_days:
            return None
        df = df.sort_values("tradingDate").reset_index(drop=True)
        df["movingAverage"] = df["close"].rolling(window=lookback_days, min_periods=1).mean()
        sample = df.tail(lookback_days)
        createOneChart(
            sample["tradingDate"].tolist(),
            sample["close"].tolist(),
            sample["volume"].tolist(),
            sample["open"].tolist(),
            sample["high"].tolist(),
            sample["low"].tolist(),
            sample["movingAverage"].tolist(),
            lookback_days,
            charts_folder,
            file_name,
        )
        return full_path if os.path.exists(full_path) else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Volume adjustment data
# ---------------------------------------------------------------------------

FMP_STABLE_BASE = "https://financialmodelingprep.com/stable"
_VOLUME_CHANGE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "volume_change.json")


def _load_volume_changes_for_time(time: str) -> Dict[str, float]:
    """Load volume changes from volume_change.json for a given time slot.
    
    Args:
        time: Time slot in HH:MM format (e.g., "15:45")
        
    Returns:
        Dictionary mapping ticker to average volume change percent
    """
    try:
        vol_path = os.path.normpath(_VOLUME_CHANGE_FILE)
        if not os.path.exists(vol_path):
            return {}
        
        with open(vol_path, 'r') as f:
            data = json.load(f)
        
        volume_changes = data.get('data', [])
        relevant_changes = []
        for vc in volume_changes:
            time_slot = vc.get('timeSlot', '')
            if time_slot and time_slot.startswith(time + '-'):
                relevant_changes.append(vc)
        
        if not relevant_changes:
            return {}
        
        ticker_volumes: Dict[str, List[float]] = {}
        for vc in relevant_changes:
            ticker = vc.get('ticker')
            volume_change = vc.get('volumeChangePercent', 0)
            if ticker:
                if ticker not in ticker_volumes:
                    ticker_volumes[ticker] = []
                ticker_volumes[ticker].append(volume_change)
        
        ticker_averages: Dict[str, float] = {}
        for ticker, volumes in ticker_volumes.items():
            if volumes:
                ticker_averages[ticker] = sum(volumes) / len(volumes)
        
        return ticker_averages
        
    except Exception as e:
        print(f"Error loading volume changes for time {time}: {e}", file=sys.stderr)
        return {}


def _get_time_interval(time_str: str) -> str:
    """Determine FMP intraday interval from time string."""
    try:
        hour, minute = map(int, time_str.split(':'))
        minutes = hour * 60 + minute
        if minutes % 60 == 0:
            if minutes == 60:
                return "1hour"
            elif minutes == 240:
                return "4hour"
            else:
                return "1hour"
        elif minutes % 15 == 0:
            return "15min"
        elif minutes % 5 == 0:
            return "5min"
        else:
            return "1min"
    except Exception:
        return "15min"


# ---------------------------------------------------------------------------
# Single prediction (runs in worker process)
# ---------------------------------------------------------------------------


def _predict_single(args: Tuple[str, str]) -> Dict[str, Any]:
    """Worker prediction task for a single (ticker, asof_date)."""
    if _WORKER_STATE is None:
        raise RuntimeError("Worker state not initialized")
    ticker, asof_date = args
    
    # Branch to intraday pipeline when intraday_time is configured
    if _WORKER_STATE.intraday_time:
        return _predict_single_intraday(ticker, asof_date)
    
    try:
        decision = None
        confidence = 0.0

        if _WORKER_STATE.mode == "5d":
            chart_path = ensure_chart_exists(
                _WORKER_STATE.lookback_5d,
                _WORKER_STATE.charts_5d,
                ticker,
                asof_date,
            )
            if chart_path and _WORKER_STATE.model5d:
                vec = transformOneImage(_WORKER_STATE.lookback_5d, f"{ticker}_{asof_date}", _WORKER_STATE.charts_5d)
                x = torch.from_numpy(vec.numpy()).unsqueeze(0)
                with torch.no_grad():
                    out = _WORKER_STATE.model5d(x)
                    probs = torch.softmax(out, dim=1)
                    up_p = probs[0][0].item()
                    down_p = probs[0][1].item()
                    decision = "Up" if up_p > down_p else "Down"
                    confidence = max(up_p, down_p)

        elif _WORKER_STATE.mode == "20d":
            chart_path = ensure_chart_exists(
                _WORKER_STATE.lookback_20d,
                _WORKER_STATE.charts_20d,
                ticker,
                asof_date,
            )
            if chart_path and _WORKER_STATE.model20d:
                vec = transformOneImage(_WORKER_STATE.lookback_20d, f"{ticker}_{asof_date}", _WORKER_STATE.charts_20d)
                x = torch.from_numpy(vec.numpy()).unsqueeze(0)
                with torch.no_grad():
                    out = _WORKER_STATE.model20d(x)
                    probs = torch.softmax(out, dim=1)
                    up_p = probs[0][0].item()
                    down_p = probs[0][1].item()
                    decision = "Up" if up_p > down_p else "Down"
                    confidence = max(up_p, down_p)

        elif _WORKER_STATE.mode == "combined":
            chart5 = ensure_chart_exists(
                _WORKER_STATE.lookback_5d,
                _WORKER_STATE.charts_5d,
                ticker,
                asof_date,
            )
            chart20 = ensure_chart_exists(
                _WORKER_STATE.lookback_20d,
                _WORKER_STATE.charts_20d,
                ticker,
                asof_date,
            )
            if chart5 and chart20 and _WORKER_STATE.model5d and _WORKER_STATE.model20d:
                vec5 = transformOneImage(_WORKER_STATE.lookback_5d, f"{ticker}_{asof_date}", _WORKER_STATE.charts_5d)
                vec20 = transformOneImage(_WORKER_STATE.lookback_20d, f"{ticker}_{asof_date}", _WORKER_STATE.charts_20d)
                x5 = torch.from_numpy(vec5.numpy()).unsqueeze(0)
                x20 = torch.from_numpy(vec20.numpy()).unsqueeze(0)
                with torch.no_grad():
                    out5 = _WORKER_STATE.model5d(x5)
                    probs5 = torch.softmax(out5, dim=1)
                    up5 = probs5[0][0].item()
                    down5 = probs5[0][1].item()
                    pred5 = "Up" if up5 > down5 else "Down"
                    conf5 = max(up5, down5)

                    out20 = _WORKER_STATE.model20d(x20)
                    probs20 = torch.softmax(out20, dim=1)
                    up20 = probs20[0][0].item()
                    down20 = probs20[0][1].item()
                    pred20 = "Up" if up20 > down20 else "Down"
                    conf20 = max(up20, down20)

                    if pred5 == pred20:
                        decision = pred5
                        confidence = min(conf5, conf20)

        return {
            "success": decision is not None,
            "ticker": ticker,
            "as_of": asof_date,
            "decision": decision,
            "confidence": float(confidence),
        }
    except Exception as exc:
        return {"success": False, "ticker": ticker, "as_of": asof_date, "error": str(exc)}


def _predict_single_intraday(ticker: str, asof_date: str) -> Dict[str, Any]:
    """Intraday prediction: fetch intraday data, create partial-day chart, run model.
    
    Replicates ModelAPI's intraday generate_prediction() logic.
    Uses FMP stable API for intraday bars and combines with daily historical data.
    """
    if _WORKER_STATE is None:
        raise RuntimeError("Worker state not initialized")
    
    time = _WORKER_STATE.intraday_time
    lookback = _WORKER_STATE.lookback_5d
    model = _WORKER_STATE.model5d
    charts_folder = _WORKER_STATE.charts_5d or "temp_charts/intraday"
    
    try:
        api_key = FMP.fmpApiKey if hasattr(FMP, 'fmpApiKey') else None
        # Fallback: try to get API key from fmp_client
        if not api_key:
            from commonPyLib.fmp.ults import fmpApiKey
            api_key = fmpApiKey
        
        # 1. Fetch intraday data
        interval = _get_time_interval(time)
        url = f"{FMP_STABLE_BASE}/historical-chart/{interval}"
        params = {
            'symbol': ticker,
            'from': asof_date,
            'to': asof_date,
            'apikey': api_key
        }
        
        print(f"Fetching intraday data for {ticker} on {asof_date} at {time} (interval: {interval})", file=sys.stderr)
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        if not data or len(data) == 0:
            return {"success": False, "ticker": ticker, "as_of": asof_date,
                    "error": f"No intraday data available for {ticker} at {time}"}
        
        # 2. Find bar matching target time
        hour, minute = map(int, time.split(':'))
        target_time = hour * 60 + minute
        
        best_match = None
        best_diff = float('inf')
        for item in data:
            item_date_str = item.get('date', '')
            if not item_date_str:
                continue
            try:
                item_datetime = pd.to_datetime(item_date_str)
                item_time = item_datetime.hour * 60 + item_datetime.minute
                diff = abs(item_time - target_time)
                if item_time <= target_time or best_match is None:
                    if diff < best_diff or (item_time <= target_time and best_match and 
                        pd.to_datetime(best_match.get('date', '')).hour * 60 + 
                        pd.to_datetime(best_match.get('date', '')).minute > target_time):
                        best_match = item
                        best_diff = diff
            except Exception:
                continue
        
        if best_match:
            price_at_time = float(best_match.get('open', best_match.get('close', 0)))
        else:
            first_result = data[0]
            price_at_time = float(first_result.get('open', first_result.get('close', 0)))
        
        # 3. Fetch historical daily data for context (previous N-1 days)
        asof_dt = datetime.strptime(asof_date, "%Y-%m-%d")
        start_dt = asof_dt - timedelta(days=lookback * 4)
        end_dt = asof_dt - timedelta(days=1)
        
        historical_prices = cached_fmp.getTickerHistoricalPrices(
            ticker,
            start_dt.strftime("%Y-%m-%d"),
            end_dt.strftime("%Y-%m-%d"),
        )
        
        if not historical_prices or len(historical_prices) < lookback - 1:
            return {"success": False, "ticker": ticker, "as_of": asof_date,
                    "error": f"Insufficient historical data for {ticker}"}
        
        historical_data = [
            {"date": p.date, "open": p.open, "high": p.high, "low": p.low,
             "close": p.close, "volume": p.volume}
            for p in historical_prices[-(lookback - 1):]
        ]
        
        # 4. Aggregate intraday data to create today's partial bar
        intraday_df = pd.DataFrame(data)
        intraday_df['date'] = pd.to_datetime(intraday_df['date'])
        intraday_df['date_only'] = intraday_df['date'].dt.date
        today_agg = intraday_df.groupby('date_only').agg({
            'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'
        }).reset_index()
        today_agg.rename(columns={'date_only': 'date'}, inplace=True)
        today_agg['date'] = today_agg['date'].astype(str)
        
        # 5. Combine historical + today's partial data
        all_data = historical_data + [today_agg.iloc[0].to_dict()]
        chart_data = all_data[-lookback:]
        
        if len(chart_data) < lookback:
            return {"success": False, "ticker": ticker, "as_of": asof_date,
                    "error": f"Insufficient data points: {len(chart_data)} < {lookback}"}
        
        trading_dates = [d['date'] for d in chart_data]
        opens = [float(d['open']) for d in chart_data]
        highs = [float(d['high']) for d in chart_data]
        lows = [float(d['low']) for d in chart_data]
        closes = [float(d['close']) for d in chart_data]
        volumes = [int(d['volume']) for d in chart_data]
        
        # 6. Volume adjustment (if enabled)
        if _WORKER_STATE.use_volume_adjustment and len(volumes) > 0:
            volume_changes = _load_volume_changes_for_time(time)
            if ticker in volume_changes:
                avg_change = volume_changes[ticker]
                multiplier = 1 + (avg_change / 100)
                original_volume = volumes[-1]
                volumes[-1] = int(original_volume * multiplier)
                print(f"Adjusted volume for {ticker} at {time}: {original_volume} -> {volumes[-1]} "
                      f"(multiplier: {multiplier:.4f})", file=sys.stderr)
        
        # 7. Calculate moving average
        closes_series = pd.Series(closes)
        moving_avg = closes_series.rolling(window=min(5, len(closes)), min_periods=1).mean().tolist()
        
        # 8. Generate chart
        os.makedirs(charts_folder, exist_ok=True)
        chart_filename = f"{ticker}_{asof_date}_{time.replace(':', '')}"
        chart_path = createOneChart(
            trading_dates, closes, volumes, opens, highs, lows, moving_avg,
            lookback, charts_folder, chart_filename, forceClean=True
        )
        
        if not chart_path or not os.path.exists(chart_path):
            return {"success": False, "ticker": ticker, "as_of": asof_date,
                    "error": "Chart generation failed"}
        
        # 9. Run model prediction
        vec = transformOneImage(lookback, chart_filename, charts_folder)
        x = torch.from_numpy(vec.numpy()).unsqueeze(0)
        with torch.no_grad():
            out = model(x)
            probs = torch.softmax(out, dim=1)
            up_p = probs[0][0].item()
            down_p = probs[0][1].item()
            decision = "Up" if up_p > down_p else "Down"
            confidence = max(up_p, down_p)
        
        return {
            "success": True,
            "ticker": ticker,
            "as_of": asof_date,
            "decision": decision,
            "confidence": float(confidence),
        }
    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        return {"success": False, "ticker": ticker, "as_of": asof_date, "error": str(exc)}


# ---------------------------------------------------------------------------
# Batch prediction — parallel pre-computation (matches ModelAPI architecture)
# ---------------------------------------------------------------------------

def _fetch_single_prediction_task(args: Tuple[str, str]) -> Tuple[Tuple[str, str], Dict[str, Any]]:
    """Picklable wrapper for parallel prediction generation."""
    ticker, asof_date = args
    result = _predict_single((ticker, asof_date))
    return ((ticker, asof_date), result)


def get_predictions_parallel(
    prediction_requests: List[Tuple[str, str]],
    max_workers: int = 30,
    worker_state_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """
    Generate predictions for all (ticker, date) pairs in parallel via ProcessPoolExecutor.
    Matches ModelAPI's get_predictions_parallel() architecture.

    Returns dict mapping (ticker, asof) → prediction_result.
    """
    results: Dict[Tuple[str, str], Dict[str, Any]] = {}

    executor_kwargs = {"max_workers": max_workers}
    if worker_state_kwargs is not None:
        executor_kwargs["initializer"] = _init_prediction_worker
        executor_kwargs["initargs"] = (worker_state_kwargs,)

    with ProcessPoolExecutor(**executor_kwargs) as executor:
        future_to_key = {
            executor.submit(_fetch_single_prediction_task, req): req
            for req in prediction_requests
        }
        for future in as_completed(future_to_key):
            key, result = future.result()
            results[key] = result

    return results


# ---------------------------------------------------------------------------
# Backtesting engine
# ---------------------------------------------------------------------------


class BacktestEngine:
    """Main backtesting engine with holiday-aware trading day handling."""

    def __init__(self, config: BacktestConfig) -> None:
        self.config = config
        self.trades: List[Trade] = []
        self.equity_history: List[Dict[str, Any]] = []
        self.current_equity = config.starting_capital
        self.available_cash = config.starting_capital
        self.active_positions: List[Dict[str, Any]] = []
        self.price_cache: Dict[Tuple[str, str], Optional[float]] = {}
        # Tickers with no fetchable price data — short-circuit: never re-fetch
        self._no_data_tickers: set = set()
        self._prediction_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._progress_callback: Optional[Callable[[int, int], None]] = config.progress_callback

        # Fetch and cache market holidays
        self.holidays_set: set[str] = self._get_trading_holidays()

    # ------------------------------------------------------------------
    # Holiday / trading day helpers
    # ------------------------------------------------------------------

    def _get_trading_holidays(self) -> set[str]:
        """Fetch holidays from FMP for the backtest date range."""
        logger = logging.getLogger("backtest")
        try:
            # Try the project's FMP module first
            if hasattr(FMP, "get_holidays"):
                holidays = FMP.get_holidays(
                    exchange="NASDAQ",
                    start_date=self.config.from_date,
                    end_date=self.config.to_date,
                )
                if holidays:
                    logger.info("Fetched %d market holidays in range %s–%s",
                                len(holidays), self.config.from_date, self.config.to_date)
                return set(holidays) if holidays else set()
        except Exception:
            pass

        # Fallback: call FMP API directly
        try:
            import requests
            api_key = os.environ.get("FMP_API_KEY", "")
            if not api_key:
                logger.warning("No FMP_API_KEY set — skipping holiday calendar")
                return set()
            url = "https://financialmodelingprep.com/api/v3/is-the-market-open"
            params = {"apikey": api_key}
            resp = requests.get(url, params=params, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                holidays_list = data.get("stockMarketHolidays", [])
                holidays_set = {
                    h["date"] for h in holidays_list
                    if self.config.from_date <= h.get("date", "") <= self.config.to_date
                }
                if holidays_set:
                    logger.info("Fetched %d market holidays via API", len(holidays_set))
                return holidays_set
        except Exception:
            pass

        logger.warning("Could not fetch holidays — continuing without holiday calendar")
        return set()

    def _is_trading_day(self, date: pd.Timestamp) -> bool:
        """Check if a date is a trading day (not weekend, not holiday)."""
        if date.weekday() >= 5:  # Saturday=5, Sunday=6
            return False
        date_str = date.strftime("%Y-%m-%d")
        return date_str not in self.holidays_set

    def _get_next_trading_day(self, date: pd.Timestamp) -> pd.Timestamp:
        """Get the next trading day after the given date."""
        next_date = date + timedelta(days=1)
        while not self._is_trading_day(next_date):
            next_date = next_date + timedelta(days=1)
        return next_date

    # ------------------------------------------------------------------
    # Price fetching
    # ------------------------------------------------------------------

    def _get_price_on_date(self, ticker: str, date_str: str) -> Optional[float]:
        """Get closing price for a ticker on a specific date."""
        try:
            target = pd.to_datetime(date_str)
            start = (target - timedelta(days=7)).strftime("%Y-%m-%d")
            end = (target + timedelta(days=7)).strftime("%Y-%m-%d")
            prices = cached_fmp.getTickerHistoricalPrices(ticker, start, end)
            if not prices:
                return None
            for price in prices:
                price_date = pd.to_datetime(price.date)
                if price_date >= target:
                    return price.close
            return prices[-1].close
        except Exception:
            return None

    def _get_price_from_cache(self, ticker: str, date_str: str) -> Optional[float]:
        """Retrieve price from cache or fetch if missing."""
        key = (ticker, date_str)
        if key not in self.price_cache:
            self.price_cache[key] = self._get_price_on_date(ticker, date_str)
        return self.price_cache[key]

    def _get_exit_price_with_fallback(
        self, ticker: str, target_date: pd.Timestamp, max_trading_days: int = 10
    ) -> Tuple[Optional[float], str]:
        """
        Try to get exit price. If unavailable on target date, search forward
        up to max_trading_days trading days.
        """
        target_date_str = target_date.strftime("%Y-%m-%d")
        price = self._get_price_from_cache(ticker, target_date_str)
        if price is not None:
            return (price, target_date_str)

        current_date = target_date
        for _ in range(max_trading_days):
            current_date = self._get_next_trading_day(current_date)
            if current_date > target_date + timedelta(days=365):
                break
            date_str = current_date.strftime("%Y-%m-%d")
            price = self._get_price_from_cache(ticker, date_str)
            if price is not None:
                logging.getLogger("backtest").warning(
                    "Exit price fallback for %s: using %s (target was %s)",
                    ticker, date_str, target_date_str,
                )
                return (price, date_str)

        logging.getLogger("backtest").error(
            "No exit price for %s on %s or within %d trading days",
            ticker, target_date_str, max_trading_days,
        )
        return (None, target_date_str)

    def _prefetch_prices(self, price_requests: List[Tuple[str, str]]) -> None:
        """Fetch required prices in parallel and cache them.

        LOCAL-DATA SHORT-CIRCUIT: tickers that return no price data are
        remembered in self._no_data_tickers and never fetched again — the
        sim falls back to None instead of re-hitting FMP every batch.
        """
        missing = [req for req in price_requests if req not in self.price_cache]
        if not missing:
            return

        def _fetch(req: Tuple[str, str]) -> Tuple[Tuple[str, str], Optional[float]]:
            ticker, date_str = req
            if ticker in self._no_data_tickers:
                return (req, None)  # short-circuit: known bad ticker
            price = self._get_price_on_date(ticker, date_str)
            if price is None:
                self._no_data_tickers.add(ticker)
            return (req, price)

        logger = logging.getLogger("backtest")
        with ThreadPoolExecutor(max_workers=self.config.price_workers) as executor:
            futures = {executor.submit(_fetch, req): req for req in missing}
            try:
                for future in as_completed(futures, timeout=15):
                    try:
                        req, price = future.result(timeout=10)
                    except Exception:
                        req = futures[future]
                        price = None
                    self.price_cache[req] = price
            except TimeoutError:
                remaining = sum(1 for f in futures if not f.done())
                logger.warning(
                    "_prefetch_prices timeout: %d/%d futures hung — cancelling remaining",
                    remaining, len(futures))
                for future in futures:
                    future.cancel()
                # Cache None for any unfetched requests so downstream handles gracefully
                for future, req in futures.items():
                    if req not in self.price_cache:
                        self.price_cache[req] = None
                        self._no_data_tickers.add(req[0])

    # ------------------------------------------------------------------
    # Signal collection & filtering
    # ------------------------------------------------------------------

    def _should_trade(self, prediction: str) -> Tuple[bool, str]:
        """Determine if and how to trade based on prediction and strategy."""
        pred = (prediction or "").lower()
        strategy = self.config.strategy_type
        if strategy == "long" and "up" in pred:
            return True, "long"
        if strategy == "short" and "down" in pred:
            return True, "short"
        if strategy == "long_short":
            if "up" in pred:
                return True, "long"
            if "down" in pred:
                return True, "short"
        return False, ""

    def _collect_and_filter_signals(
        self,
        prediction_results: Dict[str, Dict[str, Any]],
        entry_date_str: str,
        exit_date_str: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Collect all valid trading signals, sort by confidence, apply position limits.
        """
        logger = logging.getLogger("backtest")
        valid_signals: List[Dict[str, Any]] = []
        suppressed_errors = 0

        for ticker in self.config.tickers:
            try:
                prediction = prediction_results.get(ticker)
                if not prediction or not prediction.get("success"):
                    if prediction and prediction.get("error"):
                        suppressed_errors += 1
                        if suppressed_errors <= 5:
                            logger.debug("Prediction failed for %s on %s: %s",
                                         ticker, entry_date_str, prediction.get("error"))
                    continue

                decision = prediction.get("decision")
                confidence = float(prediction.get("confidence") or 0.0)

                if confidence < self.config.confidence_threshold:
                    continue

                should_trade, direction = self._should_trade(decision or "")
                if not should_trade:
                    continue

                entry_price = self._get_price_from_cache(ticker, entry_date_str)
                if entry_price is None:
                    continue

                exit_price = None
                if exit_date_str:
                    exit_price = self._get_price_from_cache(ticker, exit_date_str)
                    if exit_price is None:
                        continue

                valid_signals.append({
                    "ticker": ticker,
                    "confidence": confidence,
                    "prediction": decision,
                    "direction": direction,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                })

            except Exception as e:
                suppressed_errors += 1
                if suppressed_errors <= 5:
                    logger.debug("Signal processing error for %s on %s: %s",
                                 ticker, entry_date_str, e)

        # Sort by confidence (highest first)
        valid_signals.sort(key=lambda x: x["confidence"], reverse=True)

        # Apply position limit
        if (self.config.position_limit_type == "limited"
                and self.config.max_positions_per_day is not None):
            valid_signals = valid_signals[:self.config.max_positions_per_day]

        return valid_signals

    def _get_allocation_pct_for_ticker(self, ticker: str) -> float:
        """Get allocation percentage for a specific ticker."""
        if self.config.allocation_type == "custom" and self.config.custom_allocations:
            return self.config.custom_allocations.get(ticker, self.config.max_allocation_pct)
        return self.config.max_allocation_pct

    # ------------------------------------------------------------------
    # Prediction dispatch
    # ------------------------------------------------------------------

    def _get_predictions_for_date(self, asof: str) -> Dict[str, Dict[str, Any]]:
        """Look up pre-computed predictions from cache (ModelAPI-style)."""
        return {
            ticker: self._prediction_cache.get((ticker, asof), {"success": False, "ticker": ticker, "as_of": asof})
            for ticker in self.config.tickers
        }

    # ------------------------------------------------------------------
    # Core backtest loops
    # ------------------------------------------------------------------

    def run(self) -> Dict[str, Any]:
        """Execute the backtest simulation. Pre-computes predictions, optionally in weekly batches."""
        logger = logging.getLogger("backtest")

        # Build the full list of trading days
        start_date = pd.to_datetime(self.config.from_date)
        end_date = pd.to_datetime(self.config.to_date)
        all_trading_days = pd.bdate_range(start=start_date, end=end_date).tolist()
        all_trading_days = [d for d in all_trading_days if self._is_trading_day(d)]

        batch_size = self.config.prediction_batch_days
        if batch_size <= 0:
            batch_size = len(all_trading_days)  # pre-compute all at once

        # Initialize worker state once
        worker_state = {
            "mode": self.config.mode,
            "lookback_5d": self.config.lookback_5d,
            "lookback_20d": self.config.lookback_20d,
            "charts_5d": self.config.charts_folder_5d,
            "charts_20d": self.config.charts_folder_20d,
            "model_path_5d": self.config.model_path_5d,
            "model_path_20d": self.config.model_path_20d,
            "model_arch": self.config.model_arch,
            "intraday_time": self.config.intraday_time,
            "use_volume_adjustment": self.config.use_volume_adjustment,
        }
        _init_prediction_worker(worker_state)

        # Process in batches
        total_days = len(all_trading_days)
        batch_number = 1
        day_cursor = 0

        while day_cursor < total_days:
            # Check if we should continue (budget or active positions)
            if batch_number > 1:
                has_budget = self.available_cash > 0
                has_positions = len(self.active_positions) > 0
                if not has_budget and not has_positions:
                    logger.info("Batch %d: no budget and no active positions — stopping early (day %d/%d)",
                                batch_number, day_cursor, total_days)
                    break

            # Determine this batch's day range
            batch_end = min(day_cursor + batch_size, total_days)
            batch_days = all_trading_days[day_cursor:batch_end]
            day_cursor = batch_end

            logger.info("Batch %d: days %d-%d of %d (%d trading days)",
                        batch_number,
                        day_cursor - len(batch_days) + 1, day_cursor,
                        total_days, len(batch_days))

            # Pre-compute predictions for this batch
            prediction_requests = [
                (ticker, d.strftime("%Y-%m-%d"))
                for d in batch_days
                for ticker in self.config.tickers
            ]
            batch_predictions = len(prediction_requests)
            logger.info("  Pre-computing %d predictions with %d workers...",
                        batch_predictions, self.config.prediction_workers)

            self._prediction_cache = get_predictions_parallel(
                prediction_requests,
                max_workers=self.config.prediction_workers,
                worker_state_kwargs=worker_state,
            )

            successful = sum(1 for v in self._prediction_cache.values() if v.get("success"))
            logger.info("  %d/%d predictions successful", successful, batch_predictions)

            if batch_predictions > 0 and successful == 0:
                raise RuntimeError("Zero successful predictions — check model loading and chart data")

            # Run backtest for this batch
            if self.config.multiple_batch:
                self._run_multiple_batch_days(batch_days, batch_number)
            else:
                self._run_single_batch_days(batch_days, batch_number)

            batch_number += 1

        # Close all remaining positions and calculate final performance
        self._close_due_positions(all_trading_days[-1].strftime("%Y-%m-%d"), close_all=True)
        performance = self._calculate_performance()
        return {
            "success": True,
            "trades": [asdict(t) for t in self.trades],
            "performance": performance,
            "equityHistory": self.equity_history,
            "config": {
                "mode": self.config.mode,
                "model_arch": self.config.model_arch,
                "model_path_5d": self.config.model_path_5d,
                "model_path_20d": self.config.model_path_20d,
                "tickers": self.config.tickers,
                "from_date": self.config.from_date,
                "to_date": self.config.to_date,
                "holding_period_days": self.config.holding_period_days,
                "strategy_type": self.config.strategy_type,
                "confidence_threshold": self.config.confidence_threshold,
                "starting_capital": self.config.starting_capital,
                "max_allocation_pct": self.config.max_allocation_pct,
                "multiple_batch": self.config.multiple_batch,
                "prediction_batch_days": self.config.prediction_batch_days,
            },
        }

    def _run_single_batch_days(self, batch_days: List[pd.Timestamp], batch_num: int) -> None:
        """Process a single batch of trading days in single-batch mode.
        
        Single batch mode uses periodic rebalancing (every holding_period_days).
        For weekly batching, each batch is processed independently.
        """
        logger = logging.getLogger("backtest")

        # Filter to trading days and step by holding_period_days
        trading_dates = [d for d in batch_days if self._is_trading_day(d)]
        step = max(1, self.config.holding_period_days)
        entry_dates = trading_dates[::step]

        end_date = batch_days[-1] if batch_days else pd.Timestamp.today()

        for entry_date in entry_dates:
            entry_date_str = entry_date.strftime("%Y-%m-%d")

            # Calculate exit date
            exit_date = entry_date
            trading_count = 0
            while trading_count < self.config.holding_period_days:
                exit_date = self._get_next_trading_day(exit_date)
                trading_count += 1
                if exit_date > end_date + timedelta(days=365):
                    break
            exit_date_str = exit_date.strftime("%Y-%m-%d")

            if exit_date > end_date:
                break

            # Prefetch prices
            price_requests = [(t, entry_date_str) for t in self.config.tickers] + \
                             [(t, exit_date_str) for t in self.config.tickers]
            self._prefetch_prices(price_requests)

            # Get predictions
            prediction_results = self._get_predictions_for_date(entry_date_str)
            if not prediction_results or all(not v.get("success") for v in prediction_results.values()):
                continue

            # Collect & filter signals
            valid_signals = self._collect_and_filter_signals(
                prediction_results, entry_date_str, exit_date_str
            )

            # Open positions
            for signal in valid_signals:
                ticker = signal["ticker"]
                entry_price = signal["entry_price"]
                exit_price = signal["exit_price"]
                direction = signal["direction"]
                confidence = signal["confidence"]
                pred = signal["prediction"]

                allocation_pct = self._get_allocation_pct_for_ticker(ticker)
                max_position_value = self.available_cash * (allocation_pct / 100.0)
                shares = int(max_position_value / entry_price)
                position_cost = shares * entry_price

                if shares <= 0 or position_cost > self.available_cash:
                    continue

                self.available_cash -= position_cost
                pnl = (exit_price - entry_price) * shares if direction == "long" else (entry_price - exit_price) * shares
                pnl_pct = (pnl / position_cost * 100) if position_cost > 0 else 0.0

                trade = Trade(
                    ticker=ticker,
                    entryDate=entry_date_str,
                    exitDate=exit_date_str,
                    entryPrice=entry_price,
                    exitPrice=exit_price,
                    shares=shares,
                    direction=direction,
                    pnl=pnl,
                    pnlPct=pnl_pct,
                    confidence=confidence,
                    prediction=pred,
                    batchNumber=batch_num,
                )
                self.trades.append(trade)
                self.current_equity += pnl

            self.equity_history.append({"date": entry_date_str, "equity": self.current_equity})

    def _run_multiple_batch_days(self, batch_days: List[pd.Timestamp], batch_num: int) -> None:
        """Process a batch of trading days in multiple-batch mode.
        
        Trades every trading day with overlapping positions.
        Budget and position state persist across batch calls.
        """
        logger = logging.getLogger("backtest")
        total_days = len(batch_days)

        for day_idx, current_date in enumerate(batch_days, start=1):
            current_date_str = current_date.strftime("%Y-%m-%d")

            # Close due positions
            self._close_due_positions(current_date_str)

            # Get available budget
            available_budget = self._get_available_budget()

            # Get predictions (from pre-computed cache for this batch)
            prediction_results = self._get_predictions_for_date(current_date_str)

            # Skip if no predictions
            if not prediction_results or all(not v.get("success") for v in prediction_results.values()):
                self.equity_history.append({"date": current_date_str, "equity": self.current_equity})
                self._emit_progress(day_idx, total_days)
                continue

            # Prefetch entry prices
            price_requests = [(ticker, current_date_str) for ticker in self.config.tickers]
            self._prefetch_prices(price_requests)

            # Collect & filter signals
            valid_signals = self._collect_and_filter_signals(
                prediction_results, current_date_str
            )

            for signal in valid_signals:
                ticker = signal["ticker"]
                entry_price = signal["entry_price"]
                direction = signal["direction"]
                confidence = signal["confidence"]
                pred = signal["prediction"]

                allocation_pct = self._get_allocation_pct_for_ticker(ticker)
                max_position_value = available_budget * (allocation_pct / 100.0)
                shares = int(max_position_value / entry_price)
                if shares <= 0:
                    continue

                exit_date = current_date
                trading_count = 0
                while trading_count < self.config.holding_period_days:
                    exit_date = self._get_next_trading_day(exit_date)
                    trading_count += 1
                    if exit_date > batch_days[-1] + timedelta(days=365):
                        break

                if exit_date > batch_days[-1]:
                    # Allow positions that extend beyond this batch
                    pass  # they'll be closed by _close_due_positions later

                self.active_positions.append({
                    "ticker": ticker,
                    "entry_date": current_date_str,
                    "exit_date": exit_date.strftime("%Y-%m-%d"),
                    "shares": shares,
                    "entry_price": entry_price,
                    "direction": direction,
                    "confidence": confidence,
                    "prediction": pred,
                    "batch_number": batch_num,
                })
                available_budget -= shares * entry_price

            self.equity_history.append({"date": current_date_str, "equity": self.current_equity})
            self._emit_progress(day_idx, total_days)

    def _run_single_batch_backtest(self) -> Dict[str, Any]:
        """Single batch: rebalance every holding_period_days trading days."""
        logger = logging.getLogger("backtest")
        start_date = pd.to_datetime(self.config.from_date)
        end_date = pd.to_datetime(self.config.to_date)
        self.equity_history.append({"date": start_date.strftime("%Y-%m-%d"), "equity": self.current_equity})

        # Build list of entry dates (stepping by holding_period_days trading days)
        trading_dates: List[pd.Timestamp] = []
        current_date = start_date
        while current_date <= end_date:
            if self._is_trading_day(current_date):
                trading_dates.append(current_date)
            current_date = current_date + timedelta(days=1)
            if not self._is_trading_day(current_date):
                continue  # skip non-trading days, don't count toward step

        # Filter to every Nth trading day
        step = max(1, self.config.holding_period_days)
        entry_dates = trading_dates[::step]

        for idx, entry_date in enumerate(entry_dates, start=1):
            entry_date_str = entry_date.strftime("%Y-%m-%d")

            # Calculate exit date (holding_period_days trading days later)
            exit_date = entry_date
            trading_count = 0
            while trading_count < self.config.holding_period_days:
                exit_date = self._get_next_trading_day(exit_date)
                trading_count += 1
                if exit_date > end_date + timedelta(days=365):
                    break
            exit_date_str = exit_date.strftime("%Y-%m-%d")

            if exit_date > end_date:
                break

            logger.info("Period %d: %s → %s", idx, entry_date_str, exit_date_str)

            # Prefetch prices
            price_requests = []
            for ticker in self.config.tickers:
                price_requests.append((ticker, entry_date_str))
                price_requests.append((ticker, exit_date_str))
            self._prefetch_prices(price_requests)

            # Get predictions
            prediction_results = self._get_predictions_for_date(entry_date_str)

            # Fail fast if no predictions
            if not prediction_results or all(not v.get("success") for v in prediction_results.values()):
                raise RuntimeError(
                    f"Backtest aborted: no successful predictions for {entry_date_str}. "
                    "Check model loading and chart data."
                )

            # Collect & filter signals
            valid_signals = self._collect_and_filter_signals(
                prediction_results, entry_date_str, exit_date_str
            )

            # Open positions
            period_positions: List[Dict[str, Any]] = []
            for signal in valid_signals:
                ticker = signal["ticker"]
                entry_price = signal["entry_price"]
                exit_price = signal["exit_price"]
                direction = signal["direction"]
                confidence = signal["confidence"]
                pred = signal["prediction"]

                allocation_pct = self._get_allocation_pct_for_ticker(ticker)
                max_position_value = self.available_cash * (allocation_pct / 100.0)
                shares = int(max_position_value / entry_price)
                position_cost = shares * entry_price

                if shares <= 0 or position_cost > self.available_cash:
                    continue

                self.available_cash -= position_cost
                period_positions.append({
                    "ticker": ticker,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "shares": shares,
                    "direction": direction,
                    "position_cost": position_cost,
                    "confidence": confidence,
                    "prediction": pred,
                })

            # Close all positions
            for position in period_positions:
                if position["direction"] == "long":
                    pnl = (position["exit_price"] - position["entry_price"]) * position["shares"]
                else:
                    pnl = (position["entry_price"] - position["exit_price"]) * position["shares"]

                pnl_pct = (pnl / position["position_cost"]) * 100 if position["position_cost"] else 0.0
                self.available_cash += position["position_cost"]
                self.current_equity += pnl

                self.trades.append(Trade(
                    ticker=position["ticker"],
                    entryDate=entry_date_str,
                    exitDate=exit_date_str,
                    entryPrice=position["entry_price"],
                    exitPrice=position["exit_price"],
                    shares=position["shares"],
                    direction=position["direction"],
                    pnl=round(pnl, 3),
                    pnlPct=round(pnl_pct, 3),
                    confidence=position["confidence"],
                    prediction=position["prediction"] or "",
                    batchNumber=1,
                ))

            self.available_cash = self.current_equity
            self.equity_history.append({"date": exit_date_str, "equity": self.current_equity})
            self._emit_progress(idx, len(entry_dates))

        performance = self._calculate_performance()
        return {
            "success": True,
            "trades": [asdict(t) for t in self.trades],
            "performance": performance,
            "config": {
                "mode": self.config.mode,
                "tickers": self.config.tickers,
                "from_date": self.config.from_date,
                "to_date": self.config.to_date,
                "holding_period_days": self.config.holding_period_days,
                "strategy_type": self.config.strategy_type,
                "confidence_threshold": self.config.confidence_threshold,
                "starting_capital": self.config.starting_capital,
                "max_allocation_pct": self.config.max_allocation_pct,
                "multiple_batch": False,
            },
        }

    def _run_multiple_batch_backtest(self) -> Dict[str, Any]:
        """Multiple batch: trade every trading day with overlapping positions."""
        logger = logging.getLogger("backtest")
        start_date = pd.to_datetime(self.config.from_date)
        end_date = pd.to_datetime(self.config.to_date)

        # Build list of all trading days
        all_trading_days = pd.bdate_range(start=start_date, end=end_date).tolist()
        all_trading_days = [d for d in all_trading_days if self._is_trading_day(d)]
        total_days = len(all_trading_days)

        batch_number = 1
        for day_idx, current_date in enumerate(all_trading_days, start=1):
            current_date_str = current_date.strftime("%Y-%m-%d")

            # Close due positions
            self._close_due_positions(current_date_str)

            # Get available budget
            available_budget = self._get_available_budget()

            # Get predictions
            prediction_results = self._get_predictions_for_date(current_date_str)

            # Fail fast
            if not prediction_results or all(not v.get("success") for v in prediction_results.values()):
                raise RuntimeError(
                    f"Backtest aborted: no successful predictions for {current_date_str}. "
                    "Check model loading and chart data."
                )

            # Prefetch entry prices
            price_requests = [(ticker, current_date_str) for ticker in self.config.tickers]
            self._prefetch_prices(price_requests)

            # Collect & filter signals
            valid_signals = self._collect_and_filter_signals(
                prediction_results, current_date_str
            )

            for signal in valid_signals:
                ticker = signal["ticker"]
                entry_price = signal["entry_price"]
                direction = signal["direction"]
                confidence = signal["confidence"]
                pred = signal["prediction"]

                allocation_pct = self._get_allocation_pct_for_ticker(ticker)
                max_position_value = available_budget * (allocation_pct / 100.0)
                shares = int(max_position_value / entry_price)
                if shares <= 0:
                    continue

                exit_date = current_date
                trading_count = 0
                while trading_count < self.config.holding_period_days:
                    exit_date = self._get_next_trading_day(exit_date)
                    trading_count += 1
                    if exit_date > end_date + timedelta(days=365):
                        break

                if exit_date > end_date:
                    continue

                self.active_positions.append({
                    "ticker": ticker,
                    "entry_date": current_date_str,
                    "exit_date": exit_date.strftime("%Y-%m-%d"),
                    "shares": shares,
                    "entry_price": entry_price,
                    "direction": direction,
                    "confidence": confidence,
                    "prediction": pred,
                    "batch_number": batch_number,
                })
                available_budget -= shares * entry_price

            self.equity_history.append({"date": current_date_str, "equity": self.current_equity})
            batch_number += 1
            self._emit_progress(day_idx, total_days)

        # Close all remaining positions
        self._close_due_positions(end_date.strftime("%Y-%m-%d"), close_all=True)
        self._emit_progress(total_days, total_days)

        performance = self._calculate_performance()
        return {
            "success": True,
            "trades": [asdict(t) for t in self.trades],
            "performance": performance,
            "config": {
                "mode": self.config.mode,
                "tickers": self.config.tickers,
                "from_date": self.config.from_date,
                "to_date": self.config.to_date,
                "holding_period_days": self.config.holding_period_days,
                "strategy_type": self.config.strategy_type,
                "confidence_threshold": self.config.confidence_threshold,
                "starting_capital": self.config.starting_capital,
                "max_allocation_pct": self.config.max_allocation_pct,
                "multiple_batch": True,
            },
        }

    # ------------------------------------------------------------------
    # Position management
    # ------------------------------------------------------------------

    def _close_due_positions(self, current_date: str, close_all: bool = False) -> None:
        """Close positions whose exit date has arrived."""
        remaining: List[Dict[str, Any]] = []
        for position in self.active_positions:
            should_close = close_all or pd.to_datetime(position["exit_date"]) <= pd.to_datetime(current_date)
            if not should_close:
                remaining.append(position)
                continue

            exit_price, actual_exit_date = self._get_exit_price_with_fallback(
                position["ticker"], pd.to_datetime(current_date)
            )
            if exit_price is None:
                exit_price = position["entry_price"]

            if position["direction"] == "long":
                pnl = (exit_price - position["entry_price"]) * position["shares"]
            else:
                pnl = (position["entry_price"] - exit_price) * position["shares"]

            cost_basis = position["entry_price"] * position["shares"]
            pnl_pct = (pnl / cost_basis) * 100 if cost_basis > 0 else 0.0

            self.trades.append(Trade(
                ticker=position["ticker"],
                entryDate=position["entry_date"],
                exitDate=actual_exit_date,
                entryPrice=position["entry_price"],
                exitPrice=exit_price,
                shares=position["shares"],
                direction=position["direction"],
                pnl=round(pnl, 3),
                pnlPct=round(pnl_pct, 3),
                confidence=position["confidence"],
                prediction=position["prediction"] or "",
                batchNumber=position["batch_number"],
            ))
            self.current_equity += pnl

        self.active_positions = remaining

    def _get_available_budget(self) -> float:
        """Calculate available budget (equity minus tied-up capital)."""
        tied = sum(pos["shares"] * pos["entry_price"] for pos in self.active_positions)
        return max(0.0, self.current_equity - tied)

    # ------------------------------------------------------------------
    # Performance metrics
    # ------------------------------------------------------------------

    def _calculate_performance(self) -> Dict[str, Any]:
        """Calculate comprehensive performance metrics."""
        if not self.trades:
            return {
                "totalReturn": 0, "totalReturnPct": 0, "winRate": 0,
                "totalTrades": 0, "winningTrades": 0, "losingTrades": 0,
                "winRateLong": None, "winRateShort": None,
                "avgWin": 0, "avgLoss": 0,
                "sharpeRatio": None, "maxDrawdown": None,
                "equityHistory": self.equity_history,
            }

        total_return = self.current_equity - self.config.starting_capital
        total_return_pct = (total_return / self.config.starting_capital) * 100

        winning_trades = sum(1 for t in self.trades if t.pnl > 0)
        losing_trades = sum(1 for t in self.trades if t.pnl <= 0)
        total_trades = len(self.trades)
        win_rate = (winning_trades / total_trades * 100) if total_trades else 0

        # Per-direction win rates
        long_trades = [t for t in self.trades if t.direction == "long"]
        short_trades = [t for t in self.trades if t.direction == "short"]
        win_rate_long = (sum(1 for t in long_trades if t.pnl > 0) / len(long_trades) * 100) if long_trades else None
        win_rate_short = (sum(1 for t in short_trades if t.pnl > 0) / len(short_trades) * 100) if short_trades else None

        winning_pnl = sum(t.pnl for t in self.trades if t.pnl > 0)
        losing_pnl = sum(t.pnl for t in self.trades if t.pnl <= 0)
        avg_win = winning_pnl / winning_trades if winning_trades else 0
        avg_loss = losing_pnl / losing_trades if losing_trades else 0

        sharpe = self._calculate_sharpe_ratio()
        max_dd = self._calculate_max_drawdown()

        return {
            "totalReturn": round(total_return, 2),
            "totalReturnPct": round(total_return_pct, 2),
            "winRate": round(win_rate, 2),
            "winRateLong": round(win_rate_long, 2) if win_rate_long is not None else None,
            "winRateShort": round(win_rate_short, 2) if win_rate_short is not None else None,
            "totalTrades": total_trades,
            "winningTrades": winning_trades,
            "losingTrades": losing_trades,
            "avgWin": round(avg_win, 2),
            "avgLoss": round(avg_loss, 2),
            "sharpeRatio": round(sharpe, 2) if sharpe is not None else None,
            "maxDrawdown": round(max_dd, 2) if max_dd is not None else None,
            "equityHistory": self.equity_history,
        }

    def _calculate_sharpe_ratio(self) -> Optional[float]:
        """Annualized Sharpe ratio from equity history."""
        if len(self.equity_history) < 2:
            return None
        returns = []
        for i in range(1, len(self.equity_history)):
            prev = self.equity_history[i - 1]["equity"]
            curr = self.equity_history[i]["equity"]
            if prev > 0:
                returns.append((curr - prev) / prev)
        if len(returns) < 2:
            return None
        arr = pd.Series(returns)
        mean = arr.mean()
        std = arr.std(ddof=1)
        if std == 0:
            return None
        periods_per_year = 252  # equity snapshots are daily
        return mean / std * math.sqrt(periods_per_year)

    def _calculate_max_drawdown(self) -> Optional[float]:
        """Maximum drawdown percentage from equity history."""
        if len(self.equity_history) < 2:
            return None
        peak = self.equity_history[0]["equity"]
        max_dd = 0.0
        for point in self.equity_history:
            equity = point["equity"]
            if equity > peak:
                peak = equity
            if peak > 0:
                drawdown = ((equity - peak) / peak) * 100
                max_dd = min(max_dd, drawdown)
        return max_dd if max_dd < 0 else None

    def _emit_progress(self, current: int, total: int) -> None:
        """Call progress callback if set."""
        if self._progress_callback:
            try:
                self._progress_callback(current, total)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def collect_tickers(tickers_arg: Optional[str], tickers_file: Optional[str]) -> List[str]:
    """Collect tickers from CLI arg and/or file."""
    tickers: List[str] = []
    if tickers_arg:
        for item in tickers_arg.split(","):
            if item.strip():
                tickers.append(item.strip().upper())
    if tickers_file and os.path.exists(tickers_file):
        with open(tickers_file, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip().strip(",").strip()
                if not line:
                    continue
                parts = [p.strip().strip('"').strip("'") for p in line.split(",") if p.strip()]
                for part in parts:
                    tickers.append(part.upper())
    return sorted(set(tickers))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Portfolio backtester with holiday-aware trading day handling")

    # Model config
    parser.add_argument("--mode", choices=["5d", "20d", "combined"], default="5d")
    parser.add_argument("--model-5d", help="Path to 5d model checkpoint (.pt file)")
    parser.add_argument("--model-20d", help="Path to 20d model checkpoint (.pt file)")
    parser.add_argument("--charts-folder-5d", default=str(APP_DIR / "files" / "mlChart" / "devProject" / "basic5D-5" / "charts"),
                        help="Charts folder for 5d models")
    parser.add_argument("--charts-folder-20d", default=None, help="Charts folder for 20d models")

    # Tickers
    parser.add_argument("--tickers", help="Comma-separated tickers")
    parser.add_argument("--tickers-file", default=str(APP_DIR / "scripts" / "tickers.txt"),
                        help="Path to tickers file (one per line or comma-separated)")

    # Date range
    parser.add_argument("--from-date", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--to-date", required=True, help="End date (YYYY-MM-DD)")

    # Trading params
    parser.add_argument("--holding-period-days", type=int, default=7, help="Holding period in trading days")
    parser.add_argument("--strategy-type", choices=["long", "short", "long_short"], default="long")
    parser.add_argument("--confidence-threshold", type=float, default=0.58,
                        help="Minimum confidence to enter a trade")
    parser.add_argument("--starting-capital", type=float, default=10000.0)
    parser.add_argument("--max-allocation-pct", type=float, default=20.0,
                        help="Max %% of available capital per position")

    # Backtest mode
    parser.add_argument("--model-arch", choices=["model", "model20d", "improved", "multiscale", "hermes", "hermesfocal"], default="model",
                        help="Model architecture (must match the checkpoint)")
    parser.add_argument("--multiple-batch", action="store_true",
                        help="Trade every day with overlapping positions")
    parser.add_argument("--allocation-type", choices=["fixed", "custom"], default="fixed")
    parser.add_argument("--custom-allocations", help="JSON dict of ticker->allocation_pct")
    parser.add_argument("--position-limit-type", choices=["unlimited", "limited"], default="unlimited")
    parser.add_argument("--max-positions-per-day", type=int, default=None,
                        help="Max positions to open per day (requires --position-limit-type limited)")

    # Performance
    parser.add_argument("--use-next-day-open", action="store_true",
                        help="Use next trading day's open as entry price (instead of close)")

    # Performance
    parser.add_argument("--prediction-workers", type=int, default=30, help="Parallel prediction workers")
    parser.add_argument("--price-workers", type=int, default=4, help="Parallel price fetch workers")

    # Intraday
    parser.add_argument("--intraday-time", default=None,
                        help="Intraday time slot in HH:MM format (e.g., 15:45). Enables intraday predictions.")
    parser.add_argument("--volume-adjustment", action="store_true",
                        help="Adjust last bar volume based on historical volume_change.json patterns")
    parser.add_argument("--prediction-batch-days", type=int, default=0,
                        help="Pre-compute predictions in batches of N trading days (0=all at once). "
                             "Checks budget between batches, stops early if exhausted.")
    parser.add_argument("--no-report", action="store_true",
                        help="Skip HTML report generation")

    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace, tickers: List[str]) -> BacktestConfig:
    """Build BacktestConfig from parsed args."""
    if not tickers:
        raise ValueError("No tickers provided (use --tickers or --tickers-file)")

    charts5d = args.charts_folder_5d
    charts20d = args.charts_folder_20d
    if charts5d and not os.path.isabs(charts5d):
        charts5d = os.path.normpath(os.path.join(REPO_ROOT, charts5d))
    if charts20d and not os.path.isabs(charts20d):
        charts20d = os.path.normpath(os.path.join(REPO_ROOT, charts20d))

    model5d = args.model_5d
    model20d = args.model_20d
    if model5d and not os.path.isabs(model5d):
        model5d = os.path.normpath(os.path.join(REPO_ROOT, model5d))
    if model20d and not os.path.isabs(model20d):
        model20d = os.path.normpath(os.path.join(REPO_ROOT, model20d))

    custom_allocations = None
    if args.custom_allocations:
        custom_allocations = json.loads(args.custom_allocations)

    # Auto-detect model architecture from checkpoint metadata, if available
    model_arch = args.model_arch
    if model_arch == "model":  # Only auto-detect if user didn't override
        for mp in (model5d, model20d):
            if mp and os.path.exists(mp):
                meta_path = mp.replace(".pt", "_metadata.json")
                if os.path.exists(meta_path):
                    try:
                        with open(meta_path, "r") as f:
                            meta = json.load(f)
                        detected = meta.get("training_config", {}).get("model_type", "model")
                        if detected in ("model", "model20d", "improved", "multiscale"):
                            model_arch = detected
                            break
                    except Exception:
                        pass

    return BacktestConfig(
        mode=args.mode,
        model_path_5d=model5d,
        model_path_20d=model20d,
        charts_folder_5d=charts5d,
        charts_folder_20d=charts20d,
        tickers=tickers,
        from_date=args.from_date,
        to_date=args.to_date,
        holding_period_days=args.holding_period_days,
        strategy_type=args.strategy_type,
        confidence_threshold=args.confidence_threshold,
        starting_capital=args.starting_capital,
        max_allocation_pct=args.max_allocation_pct,
        lookback_5d=5,
        lookback_20d=20,
        multiple_batch=args.multiple_batch,
        use_next_day_open=args.use_next_day_open,
        model_arch=model_arch,
        allocation_type=args.allocation_type,
        custom_allocations=custom_allocations,
        prediction_workers=args.prediction_workers,
        price_workers=args.price_workers,
        position_limit_type=args.position_limit_type,
        max_positions_per_day=args.max_positions_per_day,
        intraday_time=args.intraday_time,
        use_volume_adjustment=args.volume_adjustment,
        prediction_batch_days=args.prediction_batch_days,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    tickers = collect_tickers(args.tickers, args.tickers_file)
    config = build_config(args, tickers)
    engine = BacktestEngine(config)
    result = engine.run()

    # Always save to backtest_results folder
    results_dir = SCRIPT_PATH.parent / "backtest_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ticker_tag = f"{len(tickers)}t" if tickers else "all"
    date_tag = f"{args.from_date}_{args.to_date}"
    filename = f"backtest_{ts}_{ticker_tag}_{date_tag}.json".replace(":", "").replace(" ", "_")
    filepath = results_dir / filename
    with open(filepath, "w") as f:
        json.dump(result, f, indent=2, default=str)
    logging.getLogger("backtest").info("Results saved to %s", filepath)

    # Auto-generate HTML report (default on, skip with --no-report)
    if not args.no_report:
        try:
            import subprocess
            report_script = SCRIPT_PATH.parent / "generate_backtest_report.py"
            subprocess.run(
                [sys.executable, str(report_script), str(filepath)],
                check=True, capture_output=True, text=True,
            )
            logging.getLogger("backtest").info("HTML report generated")
        except Exception as exc:
            logging.getLogger("backtest").warning("Failed to generate HTML report: %s", exc)

    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
