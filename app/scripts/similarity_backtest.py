#!/usr/bin/env python3
"""
Similarity-gated portfolio backtest (library-only, no live model).

Uses stored predictions from processedPredictions.npz, then only trades when a
majority of the top-K earlier similar charts (embedding cosine) actually moved
the same way in processedChange.

Example:
    python app/scripts/similarity_backtest.py \
        --project basic5D-5 \
        --from-date 2024-01-01 --to-date 2024-06-30 \
        --tickers-file app/scripts/tickers.txt \
        --confidence-threshold 0.58 \
        --strategy-type long \
        --top-k 10
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SCRIPT_PATH = Path(__file__).resolve()
APP_DIR = SCRIPT_PATH.parents[1]
REPO_ROOT = APP_DIR.parent
SCRIPTS_DIR = SCRIPT_PATH.parent

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from commonPyLib.helpers.file import AppFolderPath  # noqa: E402
import portfolio_backtest_local as pbl  # noqa: E402

CLASS_UP = 0
CLASS_DOWN = 1
CLASS_NEUTRAL = 255
INVALID = 255


def parse_chart_name(name: str) -> Tuple[str, str]:
    """Parse ticker and as-of date from V2 chart name TICKER_initial_asOf_prediction."""
    parts = str(name).split("_")
    ticker = parts[0] if parts else str(name)
    as_of = parts[2] if len(parts) >= 3 else ""
    return ticker, as_of


def _date_to_ord(date_str: str) -> int:
    if not date_str or len(date_str) < 10:
        return -1
    try:
        return datetime.strptime(date_str[:10], "%Y-%m-%d").toordinal()
    except ValueError:
        return -1


def _majority_threshold(k_found: int) -> int:
    """Strict majority: agree >= floor(k/2)+1, i.e. agree > k/2."""
    if k_found <= 0:
        return 1
    return (k_found // 2) + 1


@dataclass
class SimilarityConfig:
    project: str = "basic5D-5"
    top_k: int = 10
    min_agree: Optional[int] = None  # None = majority of found
    include_same_ticker: bool = False
    outcome_lag_days: int = 7  # calendar days approximating 5 trading days
    emb_chunk_size: int = 250_000
    future_days: int = 5


@dataclass
class GateResult:
    passed: bool
    agree: int = 0
    found: int = 0
    needed: int = 0
    neighbors: List[Dict[str, Any]] = field(default_factory=list)


class SimilarityLibrary:
    """Memmap-backed index: embeddings + stored preds + actual directions."""

    def __init__(
        self,
        project_dir: Path,
        outcome_lag_days: int = 7,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.logger = logger or logging.getLogger("similarity_backtest")
        self.project_dir = project_dir

        emb_path = project_dir / "processedEmbedding.npy"
        pred_path = project_dir / "processedPredictions.npz"

        for p in (emb_path, pred_path):
            if not p.is_file():
                raise FileNotFoundError(f"Required artifact missing: {p}")

        self.logger.info("Loading predictions from %s ...", pred_path)
        pred = np.load(pred_path, allow_pickle=True)
        self.names: np.ndarray = pred["names"]
        self.predicted: np.ndarray = np.asarray(pred["predicted"], dtype=np.uint8)
        self.confidence: np.ndarray = np.asarray(pred["confidence"], dtype=np.float32)
        n = int(len(self.names))
        self.n = n

        self.logger.info("Loading change outcomes (%d rows) ...", n)
        from src.mlResolver.processedShards import load_processed_change

        change_raw = load_processed_change(project_dir=project_dir)
        if len(change_raw) != n:
            raise ValueError(
                f"processedChange length {len(change_raw)} != predictions {n}"
            )
        # Prefer a dense (N, D) float array; fall back to row-wise parse.
        try:
            change_mat = np.asarray(change_raw, dtype=np.float32)
            if change_mat.ndim == 2 and change_mat.shape[0] == n:
                last_pct = change_mat[:, -1].astype(np.float32, copy=False)
            else:
                raise ValueError("not a dense 2d change matrix")
        except Exception:
            last_pct = np.zeros(n, dtype=np.float32)
            for i in range(n):
                try:
                    arr = np.asarray(change_raw[i], dtype=np.float32).reshape(-1)
                    if arr.size:
                        last_pct[i] = float(arr[-1])
                except Exception:
                    continue
        del change_raw
        self.last_pct = last_pct
        self.actual_dir = np.full(n, CLASS_NEUTRAL, dtype=np.uint8)
        self.actual_dir[last_pct > 0] = CLASS_UP
        self.actual_dir[last_pct < 0] = CLASS_DOWN

        self.logger.info("Parsing tickers / asOf dates ...")
        self.tickers = np.empty(n, dtype=object)
        self.as_of = np.empty(n, dtype=object)
        self.as_of_ord = np.full(n, -1, dtype=np.int32)
        ticker_to_id: Dict[str, int] = {}
        self.ticker_id = np.full(n, -1, dtype=np.int32)

        for i, name in enumerate(self.names):
            t, a = parse_chart_name(str(name))
            self.tickers[i] = t
            self.as_of[i] = a
            self.as_of_ord[i] = _date_to_ord(a)
            if t not in ticker_to_id:
                ticker_to_id[t] = len(ticker_to_id)
            self.ticker_id[i] = ticker_to_id[t]

        self.outcome_ready_ord = np.where(
            self.as_of_ord >= 0,
            self.as_of_ord + int(outcome_lag_days),
            -1,
        ).astype(np.int32)

        # (ticker, asOf) -> best row index (highest confidence)
        self.logger.info("Building (ticker, asOf) lookup ...")
        self.lookup: Dict[Tuple[str, str], int] = {}
        for i in range(n):
            key = (str(self.tickers[i]), str(self.as_of[i]))
            if not key[1]:
                continue
            prev = self.lookup.get(key)
            if prev is None or float(self.confidence[i]) > float(self.confidence[prev]):
                self.lookup[key] = i

        self.logger.info("Memmapping embeddings from %s ...", emb_path)
        self.embeddings = np.load(emb_path, mmap_mode="r")
        if self.embeddings.shape[0] != n:
            raise ValueError(
                f"Embedding rows {self.embeddings.shape[0]} != predictions {n}"
            )
        self.emb_dim = int(self.embeddings.shape[1])

        up = int(np.sum(self.actual_dir == CLASS_UP))
        down = int(np.sum(self.actual_dir == CLASS_DOWN))
        self.logger.info(
            "Library ready: N=%d, lookup keys=%d, actual Up=%d Down=%d, emb_dim=%d",
            n, len(self.lookup), up, down, self.emb_dim,
        )

    def get_prediction(self, ticker: str, as_of: str) -> Dict[str, Any]:
        idx = self.lookup.get((ticker.upper(), as_of))
        if idx is None:
            return {
                "success": False,
                "ticker": ticker,
                "as_of": as_of,
                "error": "not_in_library",
            }
        pred_cls = int(self.predicted[idx])
        if pred_cls == INVALID:
            return {
                "success": False,
                "ticker": ticker,
                "as_of": as_of,
                "error": "invalid_prediction",
            }
        decision = "Up" if pred_cls == CLASS_UP else "Down"
        return {
            "success": True,
            "ticker": ticker,
            "as_of": as_of,
            "decision": decision,
            "confidence": float(self.confidence[idx]),
            "library_index": int(idx),
            "predicted_class": pred_cls,
        }

    def _query_vector(self, idx: int) -> np.ndarray:
        vec = np.asarray(self.embeddings[idx], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-8:
            return vec
        return vec / norm

    def check_majority_batch(
        self,
        query_indices: List[int],
        predicted_classes: List[int],
        top_k: int,
        min_agree: Optional[int],
        include_same_ticker: bool,
        emb_chunk_size: int,
    ) -> List[GateResult]:
        """For each query, top-K eligible neighbors by cosine; majority on actuals."""
        q = len(query_indices)
        if q == 0:
            return []

        query_asof = np.array([self.as_of_ord[i] for i in query_indices], dtype=np.int32)
        query_ticker = np.array([self.ticker_id[i] for i in query_indices], dtype=np.int32)
        query_vecs = np.stack([self._query_vector(i) for i in query_indices], axis=0)  # (Q, D)

        # Track top-k per query: scores descending
        best_scores = np.full((q, top_k), -np.inf, dtype=np.float32)
        best_idx = np.full((q, top_k), -1, dtype=np.int64)

        n = self.n
        chunk = max(10_000, int(emb_chunk_size))
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            block = np.asarray(self.embeddings[start:end], dtype=np.float32)
            # Export pipeline already L2-normalizes; skip renormalize for speed.
            sims = block @ query_vecs.T  # (chunk, Q)

            ready = self.outcome_ready_ord[start:end]
            tids = self.ticker_id[start:end]

            for qi in range(q):
                if query_asof[qi] < 0:
                    continue
                eligible = ready < query_asof[qi]
                eligible &= ready >= 0
                if not include_same_ticker:
                    eligible &= tids != query_ticker[qi]
                # exclude self if in this chunk
                q_global = query_indices[qi]
                if start <= q_global < end:
                    eligible[q_global - start] = False

                if not np.any(eligible):
                    continue

                col = sims[:, qi].copy()
                col[~eligible] = -np.inf

                # merge chunk top-k into running top-k
                k_local = min(top_k, int(np.sum(np.isfinite(col) & (col > -np.inf))))
                if k_local <= 0:
                    continue
                # take up to top_k from this chunk
                take = min(top_k, end - start)
                part = np.argpartition(-col, kth=min(take, col.size) - 1)[:take]
                part = part[np.argsort(-col[part])]
                for local_i in part:
                    score = float(col[local_i])
                    if not np.isfinite(score) or score == -np.inf:
                        break
                    global_i = start + int(local_i)
                    # insert into best if better than current worst
                    if score > best_scores[qi, -1]:
                        best_scores[qi, -1] = score
                        best_idx[qi, -1] = global_i
                        order = np.argsort(-best_scores[qi])
                        best_scores[qi] = best_scores[qi, order]
                        best_idx[qi] = best_idx[qi, order]

        results: List[GateResult] = []
        for qi in range(q):
            idxs = [int(j) for j in best_idx[qi] if j >= 0]
            scores = [float(s) for s, j in zip(best_scores[qi], best_idx[qi]) if j >= 0]
            k_found = len(idxs)
            if k_found == 0:
                results.append(GateResult(passed=False, agree=0, found=0, needed=1))
                continue

            target = int(predicted_classes[qi])
            agree = 0
            neighbors: List[Dict[str, Any]] = []
            for j, score in zip(idxs, scores):
                actual = int(self.actual_dir[j])
                matches = actual == target
                if matches:
                    agree += 1
                neighbors.append({
                    "name": str(self.names[j]),
                    "ticker": str(self.tickers[j]),
                    "asOf": str(self.as_of[j]),
                    "cosine": round(score, 4),
                    "similarity": round(max(0.0, score) * 100.0, 2),
                    "actualDir": "Up" if actual == CLASS_UP else ("Down" if actual == CLASS_DOWN else "Neutral"),
                    "lastPct": round(float(self.last_pct[j]), 4),
                    "supports": bool(matches),
                })

            needed = int(min_agree) if min_agree is not None else _majority_threshold(k_found)
            passed = agree >= needed
            results.append(GateResult(
                passed=passed,
                agree=agree,
                found=k_found,
                needed=needed,
                neighbors=neighbors,
            ))
        return results


class SimilarityBacktestEngine(pbl.BacktestEngine):
    """Portfolio engine using library predictions + similarity majority gate."""

    def __init__(
        self,
        config: pbl.BacktestConfig,
        library: SimilarityLibrary,
        sim_config: SimilarityConfig,
    ) -> None:
        super().__init__(config)
        self.library = library
        self.sim_config = sim_config
        self.gate_stats = {
            "model_pass": 0,
            "similarity_rejected": 0,
            "similarity_passed": 0,
            "not_in_library": 0,
        }
        # (ticker, entryDate) -> gate metadata for report enrichment
        self._sim_meta: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def run(self) -> Dict[str, Any]:
        logger = logging.getLogger("similarity_backtest")
        start_date = pd.to_datetime(self.config.from_date)
        end_date = pd.to_datetime(self.config.to_date)
        all_trading_days = pd.bdate_range(start=start_date, end=end_date).tolist()
        all_trading_days = [d for d in all_trading_days if self._is_trading_day(d)]

        if not all_trading_days:
            raise RuntimeError("No trading days in range")

        batch_size = self.config.prediction_batch_days
        if batch_size <= 0:
            batch_size = len(all_trading_days)

        total_days = len(all_trading_days)
        batch_number = 1
        day_cursor = 0

        while day_cursor < total_days:
            if batch_number > 1:
                has_budget = self.available_cash > 0
                has_positions = len(self.active_positions) > 0
                if not has_budget and not has_positions and self.config.multiple_batch:
                    logger.info(
                        "Batch %d: no budget and no active positions — stopping early",
                        batch_number,
                    )
                    break

            batch_end = min(day_cursor + batch_size, total_days)
            batch_days = all_trading_days[day_cursor:batch_end]
            day_cursor = batch_end

            logger.info(
                "Batch %d: days %d-%d of %d (%d trading days) — library predictions",
                batch_number,
                day_cursor - len(batch_days) + 1,
                day_cursor,
                total_days,
                len(batch_days),
            )

            self._prediction_cache = {}
            hits = 0
            for d in batch_days:
                asof = d.strftime("%Y-%m-%d")
                for ticker in self.config.tickers:
                    result = self.library.get_prediction(ticker, asof)
                    self._prediction_cache[(ticker, asof)] = result
                    if result.get("success"):
                        hits += 1
                    else:
                        self.gate_stats["not_in_library"] += 1

            logger.info(
                "  Library hits: %d / %d ticker-days",
                hits,
                len(batch_days) * len(self.config.tickers),
            )

            if self.config.multiple_batch:
                self._run_multiple_batch_days(batch_days, batch_number)
            else:
                self._run_single_batch_days(batch_days, batch_number)

            batch_number += 1

        self._close_due_positions(all_trading_days[-1].strftime("%Y-%m-%d"), close_all=True)
        performance = self._calculate_performance()

        trades_out: List[Dict[str, Any]] = []
        for t in self.trades:
            row = asdict(t)
            extra = self._sim_meta.get((t.ticker, t.entryDate))
            if extra:
                row.update(extra)
            trades_out.append(row)

        return {
            "success": True,
            "trades": trades_out,
            "performance": performance,
            "equityHistory": self.equity_history,
            "similarityStats": dict(self.gate_stats),
            "config": {
                "mode": "similarity_gated",
                "project": self.sim_config.project,
                "top_k": self.sim_config.top_k,
                "min_agree": self.sim_config.min_agree,
                "include_same_ticker": self.sim_config.include_same_ticker,
                "outcome_lag_days": self.sim_config.outcome_lag_days,
                "tickers": self.config.tickers,
                "from_date": self.config.from_date,
                "to_date": self.config.to_date,
                "holding_period_days": self.config.holding_period_days,
                "strategy_type": self.config.strategy_type,
                "confidence_threshold": self.config.confidence_threshold,
                "starting_capital": self.config.starting_capital,
                "max_allocation_pct": self.config.max_allocation_pct,
                "multiple_batch": self.config.multiple_batch,
            },
        }

    def _collect_and_filter_signals(
        self,
        prediction_results: Dict[str, Dict[str, Any]],
        entry_date_str: str,
        exit_date_str: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        logger = logging.getLogger("similarity_backtest")
        candidates: List[Dict[str, Any]] = []

        for ticker in self.config.tickers:
            prediction = prediction_results.get(ticker)
            if not prediction or not prediction.get("success"):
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

            lib_idx = prediction.get("library_index")
            if lib_idx is None:
                continue
            pred_cls = prediction.get("predicted_class")
            if pred_cls is None:
                pred_cls = CLASS_UP if str(decision).lower().startswith("up") else CLASS_DOWN

            candidates.append({
                "ticker": ticker,
                "confidence": confidence,
                "prediction": decision,
                "direction": direction,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "library_index": int(lib_idx),
                "predicted_class": int(pred_cls),
            })

        if not candidates:
            return []

        self.gate_stats["model_pass"] += len(candidates)

        gates = self.library.check_majority_batch(
            query_indices=[c["library_index"] for c in candidates],
            predicted_classes=[c["predicted_class"] for c in candidates],
            top_k=self.sim_config.top_k,
            min_agree=self.sim_config.min_agree,
            include_same_ticker=self.sim_config.include_same_ticker,
            emb_chunk_size=self.sim_config.emb_chunk_size,
        )

        valid: List[Dict[str, Any]] = []
        for cand, gate in zip(candidates, gates):
            meta = {
                "similarityAgree": gate.agree,
                "similarityFound": gate.found,
                "similarityNeeded": gate.needed,
                "similarityNeighbors": gate.neighbors,
            }
            if not gate.passed:
                self.gate_stats["similarity_rejected"] += 1
                logger.debug(
                    "Similarity reject %s %s: %d/%d (need %d)",
                    cand["ticker"], entry_date_str, gate.agree, gate.found, gate.needed,
                )
                continue

            self.gate_stats["similarity_passed"] += 1
            cand.update(meta)
            self._sim_meta[(cand["ticker"], entry_date_str)] = meta
            valid.append(cand)

        valid.sort(key=lambda x: x["confidence"], reverse=True)
        if (
            self.config.position_limit_type == "limited"
            and self.config.max_positions_per_day is not None
        ):
            valid = valid[: self.config.max_positions_per_day]
        return valid


def resolve_project_dir(project: str) -> Path:
    (
        project_folder_path,
        _,
        _,
        _,
        _,
        _,
    ) = AppFolderPath.getMLChartProjectFolderPath(project)
    return Path(project_folder_path)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Similarity-gated portfolio backtest (library predictions + neighbor actuals)"
    )
    parser.add_argument("--project", default="basic5D-5", help="ML chart project name")
    parser.add_argument("--tickers", help="Comma-separated tickers")
    parser.add_argument(
        "--tickers-file",
        default=None,
        help="File with tickers (default: app/scripts/tickers.txt if --tickers omitted)",
    )
    parser.add_argument("--from-date", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--to-date", required=True, help="End date YYYY-MM-DD")
    parser.add_argument("--holding-period-days", type=int, default=7)
    parser.add_argument(
        "--strategy-type",
        choices=["long", "short", "long_short"],
        default="long",
    )
    parser.add_argument("--confidence-threshold", type=float, default=0.58)
    parser.add_argument("--starting-capital", type=float, default=10000.0)
    parser.add_argument("--max-allocation-pct", type=float, default=20.0)
    parser.add_argument("--multiple-batch", action="store_true")
    parser.add_argument("--allocation-type", choices=["fixed", "custom"], default="fixed")
    parser.add_argument("--custom-allocations", help="JSON dict ticker->allocation_pct")
    parser.add_argument(
        "--position-limit-type",
        choices=["unlimited", "limited"],
        default="unlimited",
    )
    parser.add_argument("--max-positions-per-day", type=int, default=None)
    parser.add_argument("--use-next-day-open", action="store_true")
    parser.add_argument("--price-workers", type=int, default=4)
    parser.add_argument(
        "--prediction-batch-days",
        type=int,
        default=0,
        help="Process trading days in batches of N (0=all)",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Max similar neighbors")
    parser.add_argument(
        "--min-agree",
        type=int,
        default=None,
        help="Override majority rule with fixed minimum agreeing neighbors",
    )
    parser.add_argument(
        "--include-same-ticker",
        action="store_true",
        help="Allow same-ticker neighbors (default: exclude)",
    )
    parser.add_argument(
        "--outcome-lag-days",
        type=int,
        default=7,
        help="Calendar days after neighbor asOf before its 5-day outcome is considered known",
    )
    parser.add_argument(
        "--emb-chunk-size",
        type=int,
        default=250_000,
        help="Embedding rows per similarity matmul chunk",
    )
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace, tickers: List[str]) -> pbl.BacktestConfig:
    custom_allocations = None
    if args.custom_allocations:
        custom_allocations = json.loads(args.custom_allocations)

    return pbl.BacktestConfig(
        mode="5d",
        model_path_5d=None,
        model_path_20d=None,
        charts_folder_5d=None,
        charts_folder_20d=None,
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
        allocation_type=args.allocation_type,
        custom_allocations=custom_allocations,
        prediction_workers=1,
        price_workers=args.price_workers,
        model_arch="model",
        position_limit_type=args.position_limit_type,
        max_positions_per_day=args.max_positions_per_day,
        use_next_day_open=args.use_next_day_open,
        prediction_batch_days=args.prediction_batch_days,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logger = logging.getLogger("similarity_backtest")

    tickers = pbl.collect_tickers(args.tickers, args.tickers_file)
    if not tickers and not args.tickers and args.tickers_file is None:
        default_file = str(APP_DIR / "scripts" / "tickers.txt")
        tickers = pbl.collect_tickers(None, default_file)
    if not tickers:
        raise SystemExit("No tickers provided (use --tickers or --tickers-file)")

    project_dir = resolve_project_dir(args.project)
    if not project_dir.is_dir():
        raise SystemExit(f"Project folder not found: {project_dir}")

    sim_config = SimilarityConfig(
        project=args.project,
        top_k=args.top_k,
        min_agree=args.min_agree,
        include_same_ticker=args.include_same_ticker,
        outcome_lag_days=args.outcome_lag_days,
        emb_chunk_size=args.emb_chunk_size,
    )

    library = SimilarityLibrary(
        project_dir,
        outcome_lag_days=sim_config.outcome_lag_days,
        logger=logger,
    )
    config = build_config(args, tickers)
    engine = SimilarityBacktestEngine(config, library, sim_config)
    result = engine.run()

    results_dir = SCRIPTS_DIR / "backtest_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ticker_tag = f"{len(tickers)}t"
    date_tag = f"{args.from_date}_{args.to_date}"
    filename = (
        f"similarity_backtest_{ts}_{ticker_tag}_{date_tag}.json"
        .replace(":", "")
        .replace(" ", "_")
    )
    filepath = results_dir / filename
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    logger.info("Results saved to %s", filepath)
    logger.info("Similarity stats: %s", json.dumps(result.get("similarityStats", {})))

    if not args.no_report:
        try:
            import subprocess

            report_script = SCRIPTS_DIR / "generate_backtest_report.py"
            subprocess.run(
                [sys.executable, str(report_script), str(filepath)],
                check=True,
                capture_output=True,
                text=True,
            )
            logger.info("HTML report generated")
        except Exception as exc:
            logger.warning("Failed to generate HTML report: %s", exc)

    # Compact console summary (full JSON is on disk)
    perf = result.get("performance", {})
    stats = result.get("similarityStats", {})
    print(json.dumps({
        "resultsFile": str(filepath),
        "performance": {
            "totalReturnPct": perf.get("totalReturnPct"),
            "winRate": perf.get("winRate"),
            "totalTrades": perf.get("totalTrades"),
            "sharpeRatio": perf.get("sharpeRatio"),
            "maxDrawdown": perf.get("maxDrawdown"),
        },
        "similarityStats": stats,
    }, indent=2))


if __name__ == "__main__":
    main()
