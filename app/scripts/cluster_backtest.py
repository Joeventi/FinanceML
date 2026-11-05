#!/usr/bin/env python3
"""
Cluster-routed portfolio backtest (library mode).

For each library chart (ticker, asOf):
  1. Take its stored embedding
  2. Find nearest cluster centroid(s)
  3. Run specialist model(s) on the chart matrix
  4. Trade with the same portfolio engine as portfolio_backtest_local

Ensemble modes (--ensemble-mode, default single):
  single              Nearest centroid specialist only (original)
  majority            Top-K specialists: Up only if >=2 confident Up
  at_least_one        Top-K: Up if >=1 confident Up
  at_least_one_no_down Top-K: Up if >=1 confident Up and no confident Down

"Confident" = class probability >= --confidence-threshold.

Example:
    python app/scripts/cluster_backtest.py \\
        --project basic5D-5 \\
        --cluster-file app/files/mlChart/devProject/basic5D-5/clusters/k10_all/processedCluster.npz \\
        --from-date 2024-01-01 --to-date 2024-06-30 \\
        --tickers AAPL,MSFT,GOOGL \\
        --confidence-threshold 0.58 \\
        --ensemble-mode majority --top-k 3 \\
        --strategy-type long \\
        --model-arch model
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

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
from src.mlResolver.processedShards import has_processed_data, load_processed_x  # noqa: E402
import portfolio_backtest_local as pbl  # noqa: E402
import process_embeddings as pe  # noqa: E402

CLASS_UP = 0
CLASS_DOWN = 1

ENSEMBLE_MODES = (
    "single",
    "majority",
    "at_least_one",
    "at_least_one_no_down",
)


def parse_chart_name(name: str) -> Tuple[str, str]:
    parts = str(name).split("_")
    ticker = parts[0] if parts else str(name)
    as_of = parts[2] if len(parts) >= 3 else ""
    return ticker, as_of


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


def _checkpoint_version(path: Path) -> int:
    """Model-...-model_checkpoint.pt -> 0; Model-...-model-7_checkpoint.pt -> 7."""
    m = re.search(r"-model(?:-(\d+))?_checkpoint\.pt$", path.name, re.IGNORECASE)
    if not m:
        return -1
    return int(m.group(1) or 0)


def resolve_specialist_checkpoints(
    models_dir: Path,
    project: str,
    k: int,
    model_arch: str = "model",
) -> Dict[int, Path]:
    """
    Pick the best checkpoint per cluster id for the given architecture.

    Matches: Model-{project}-c{N}-*-{arch}[_-{ver}]_checkpoint.pt
    Prefers highest version suffix, then newest mtime.
    """
    arch = model_arch.lower().strip()
    if arch in {"5d", "base"}:
        arch = "model"

    # Exclude improved/hermes/etc when asking for base model
    out: Dict[int, Path] = {}
    for cid in range(k):
        needle = f"Model-{project}-c{cid}-"
        candidates: List[Path] = []
        for p in models_dir.glob(f"Model-{project}-c{cid}-*_checkpoint.pt"):
            name = p.name
            if needle not in name:
                continue
            # Architecture token must appear as -{arch}_ or -{arch}-N_
            if arch == "model":
                if "-improved" in name or "-multiscale" in name or "-hermes" in name:
                    continue
                if "-model_checkpoint.pt" not in name and not re.search(r"-model-\d+_checkpoint\.pt$", name):
                    continue
            else:
                if f"-{arch}_checkpoint.pt" not in name and not re.search(
                    rf"-{re.escape(arch)}-\d+_checkpoint\.pt$", name
                ):
                    continue
            candidates.append(p)

        if not candidates:
            continue
        # Prefer newest file, then highest -model-N suffix (so a fresh retrain beats older -5)
        candidates.sort(key=lambda p: (p.stat().st_mtime, _checkpoint_version(p)), reverse=True)
        out[cid] = candidates[0]
    return out


@dataclass
class ClusterBacktestConfig:
    project: str = "basic5D-5"
    cluster_file: str = ""
    models_dir: str = ""
    model_arch: str = "model"
    device: str = "cpu"
    predict_batch_size: int = 64
    ensemble_mode: str = "single"
    top_k: int = 3
    confidence_threshold: float = 0.58


class ClusterRouterLibrary:
    """Route library charts to specialist models via embedding centroids."""

    def __init__(
        self,
        project_dir: Path,
        cluster_file: Path,
        specialist_paths: Dict[int, Path],
        device: torch.device,
        model_arch: str,
        predict_batch_size: int = 64,
        ensemble_mode: str = "single",
        top_k: int = 3,
        confidence_threshold: float = 0.58,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.logger = logger or logging.getLogger("cluster_backtest")
        self.device = device
        self.predict_batch_size = max(1, int(predict_batch_size))
        self.model_arch = model_arch
        mode = (ensemble_mode or "single").strip().lower()
        if mode not in ENSEMBLE_MODES:
            raise ValueError(f"Unknown ensemble_mode={ensemble_mode!r}; choose from {ENSEMBLE_MODES}")
        self.ensemble_mode = mode
        self.top_k = max(1, int(top_k))
        self.confidence_threshold = float(confidence_threshold)

        data = np.load(cluster_file, allow_pickle=True)
        self.names = data["names"]
        self.centroids = np.asarray(data["centroids"], dtype=np.float32)
        norms = np.linalg.norm(self.centroids, axis=1, keepdims=True)
        self.centroids = self.centroids / np.maximum(norms, 1e-8)
        self.k = int(data["k"]) if "k" in data.files else int(self.centroids.shape[0])
        self.n = len(self.names)

        emb_path = project_dir / "processedEmbedding.npy"
        if not emb_path.is_file():
            raise FileNotFoundError(emb_path)
        if not has_processed_data(project_dir):
            raise FileNotFoundError(f"processedX shards/legacy missing under {project_dir}")

        self.embeddings = np.load(emb_path, mmap_mode="r")
        if self.embeddings.shape[0] < self.n:
            raise ValueError("Embedding rows shorter than cluster names")

        self.logger.info("Building (ticker, asOf) lookup (%d names) ...", self.n)
        self.lookup: Dict[Tuple[str, str], int] = {}
        for i, name in enumerate(self.names):
            t, a = parse_chart_name(str(name))
            if not a:
                continue
            key = (t.upper(), a)
            if key not in self.lookup:
                self.lookup[key] = i

        missing = [c for c in range(self.k) if c not in specialist_paths]
        if missing:
            raise FileNotFoundError(
                f"Missing specialist checkpoints for clusters: {missing}. "
                f"Found: {sorted(specialist_paths)}"
            )

        self.logger.info("Loading %d specialist models (%s) ...", len(specialist_paths), model_arch)
        self.models: Dict[int, torch.nn.Module] = {}
        self.checkpoint_paths: Dict[int, str] = {}
        for cid, path in sorted(specialist_paths.items()):
            model, _cfg = pe.load_checkpoint_model(path, device, model_arch)
            self.models[cid] = model
            self.checkpoint_paths[cid] = str(path)
            self.logger.info("  c%02d <- %s", cid, path.name)

        self.logger.info("Indexing processedX matrices (lazy pass on demand) ...")
        self._project_dir = project_dir
        self._x_raw: Any = None
        self._matrix_cache: Dict[int, np.ndarray] = {}

        self.stats = {
            "not_in_library": 0,
            "routed": 0,
            "predict_fail": 0,
            "ensemble_pass": 0,
            "ensemble_reject": 0,
            "by_cluster": {str(c): 0 for c in range(self.k)},
            "ensemble_mode": self.ensemble_mode,
            "top_k": self.top_k if self.ensemble_mode != "single" else 1,
            "confidence_threshold": self.confidence_threshold,
        }
        self.logger.info(
            "Ensemble mode=%s top_k=%d confidence_threshold=%.4f",
            self.ensemble_mode,
            self.top_k if self.ensemble_mode != "single" else 1,
            self.confidence_threshold,
        )

    def _ensure_x(self) -> None:
        if self._x_raw is None:
            self.logger.info("Loading processedX into memory for specialist inference ...")
            self._x_raw = load_processed_x(project_dir=self._project_dir)

    def _matrix_at(self, idx: int) -> Optional[np.ndarray]:
        cached = self._matrix_cache.get(idx)
        if cached is not None:
            return cached
        self._ensure_x()
        mat = pe._matrix_from_item(self._x_raw[idx])
        if mat is None:
            return None
        self._matrix_cache[idx] = mat
        return mat

    def nearest_clusters(self, emb: np.ndarray, top_k: int = 1) -> List[Tuple[int, float]]:
        """Return top_k (cluster_id, cosine) pairs sorted by similarity desc."""
        vec = np.asarray(emb, dtype=np.float32).reshape(-1)
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-8:
            vec = vec / nrm
        sims = self.centroids @ vec
        k = max(1, min(int(top_k), int(sims.shape[0])))
        if k == 1:
            cid = int(np.argmax(sims))
            return [(cid, float(sims[cid]))]
        # argpartition then sort the shortlist
        part = np.argpartition(-sims, k - 1)[:k]
        ordered = sorted(part, key=lambda i: float(sims[int(i)]), reverse=True)
        return [(int(i), float(sims[int(i)])) for i in ordered]

    def nearest_cluster(self, emb: np.ndarray) -> Tuple[int, float]:
        return self.nearest_clusters(emb, top_k=1)[0]

    def _predict_specialist(self, cid: int, matrix: np.ndarray) -> Dict[str, Any]:
        model = self.models[cid]
        x = pe.prepare_batch_input([matrix], is_20d=False).to(self.device)
        with torch.no_grad():
            logits = model(x)
            probs = F.softmax(logits, dim=1)[0]
            up_p = float(probs[0].item())
            down_p = float(probs[1].item())
        decision = "Up" if up_p >= down_p else "Down"
        confidence = max(up_p, down_p)
        return {
            "cluster_id": cid,
            "decision": decision,
            "confidence": confidence,
            "up_p": up_p,
            "down_p": down_p,
            "probs": [up_p, down_p],
            "specialist": self.checkpoint_paths[cid],
            "confident_up": up_p >= self.confidence_threshold,
            "confident_down": down_p >= self.confidence_threshold,
        }

    def _apply_ensemble_vote(
        self, votes: List[Dict[str, Any]]
    ) -> Tuple[bool, str, float, Dict[str, Any]]:
        """
        Apply ensemble rule over top-K specialist votes.

        Returns (trade_up, decision, confidence, detail).
        """
        up_votes = [v for v in votes if v["confident_up"]]
        down_votes = [v for v in votes if v["confident_down"]]
        n_up = len(up_votes)
        n_down = len(down_votes)
        detail = {
            "n_confident_up": n_up,
            "n_confident_down": n_down,
            "up_cluster_ids": [v["cluster_id"] for v in up_votes],
            "down_cluster_ids": [v["cluster_id"] for v in down_votes],
        }

        mode = self.ensemble_mode
        if mode == "majority":
            pass_vote = n_up >= 2
        elif mode == "at_least_one":
            pass_vote = n_up >= 1
        elif mode == "at_least_one_no_down":
            pass_vote = n_up >= 1 and n_down == 0
        else:
            pass_vote = False

        if pass_vote:
            conf = max(v["up_p"] for v in up_votes)
            return True, "Up", float(conf), detail
        # Reject: Hold with confidence 0 so portfolio engine skips
        return False, "Hold", 0.0, detail

    def get_prediction(self, ticker: str, as_of: str) -> Dict[str, Any]:
        idx = self.lookup.get((ticker.upper(), as_of))
        if idx is None:
            self.stats["not_in_library"] += 1
            return {
                "success": False,
                "ticker": ticker,
                "as_of": as_of,
                "error": "not_in_library",
            }
        try:
            emb = np.asarray(self.embeddings[idx], dtype=np.float32)
            use_k = 1 if self.ensemble_mode == "single" else min(self.top_k, self.k)
            neighbors = self.nearest_clusters(emb, top_k=use_k)
            primary_cid, primary_cos = neighbors[0]
            matrix = self._matrix_at(idx)
            if matrix is None:
                self.stats["predict_fail"] += 1
                return {
                    "success": False,
                    "ticker": ticker,
                    "as_of": as_of,
                    "error": "bad_matrix",
                    "cluster_id": primary_cid,
                }

            if self.ensemble_mode == "single":
                vote = self._predict_specialist(primary_cid, matrix)
                decision = vote["decision"]
                confidence = vote["confidence"]
                self.stats["routed"] += 1
                self.stats["by_cluster"][str(primary_cid)] = (
                    self.stats["by_cluster"].get(str(primary_cid), 0) + 1
                )
                return {
                    "success": True,
                    "ticker": ticker,
                    "as_of": as_of,
                    "decision": decision,
                    "confidence": confidence,
                    "cluster_id": primary_cid,
                    "cluster_cosine": round(primary_cos, 4),
                    "library_index": int(idx),
                    "predicted_class": CLASS_UP if decision == "Up" else CLASS_DOWN,
                    "probs": vote["probs"],
                    "specialist": vote["specialist"],
                    "ensemble_mode": "single",
                    "top_clusters": [
                        {"cluster_id": primary_cid, "cosine": round(primary_cos, 4)}
                    ],
                }

            votes: List[Dict[str, Any]] = []
            top_meta: List[Dict[str, Any]] = []
            for cid, cos in neighbors:
                v = self._predict_specialist(cid, matrix)
                v["cosine"] = float(cos)
                votes.append(v)
                top_meta.append(
                    {
                        "cluster_id": cid,
                        "cosine": round(float(cos), 4),
                        "decision": v["decision"],
                        "confidence": round(v["confidence"], 4),
                        "up_p": round(v["up_p"], 4),
                        "down_p": round(v["down_p"], 4),
                        "confident_up": v["confident_up"],
                        "confident_down": v["confident_down"],
                    }
                )
                self.stats["by_cluster"][str(cid)] = self.stats["by_cluster"].get(str(cid), 0) + 1

            trade_up, decision, confidence, vote_detail = self._apply_ensemble_vote(votes)
            self.stats["routed"] += 1
            if trade_up:
                self.stats["ensemble_pass"] += 1
            else:
                self.stats["ensemble_reject"] += 1

            return {
                "success": True,
                "ticker": ticker,
                "as_of": as_of,
                "decision": decision,
                "confidence": confidence,
                "cluster_id": primary_cid,
                "cluster_cosine": round(primary_cos, 4),
                "library_index": int(idx),
                "predicted_class": CLASS_UP if decision == "Up" else CLASS_DOWN,
                "probs": [votes[0]["up_p"], votes[0]["down_p"]],
                "specialist": votes[0]["specialist"],
                "ensemble_mode": self.ensemble_mode,
                "top_k": use_k,
                "top_clusters": top_meta,
                "vote": vote_detail,
            }
        except Exception as exc:
            self.stats["predict_fail"] += 1
            return {
                "success": False,
                "ticker": ticker,
                "as_of": as_of,
                "error": str(exc),
            }

    def preload_matrices_for_indices(self, indices: Sequence[int]) -> None:
        """One pass over processedX to cache matrices for a set of library indices."""
        needed = {int(i) for i in indices if int(i) not in self._matrix_cache}
        if not needed:
            return
        self._ensure_x()
        self.logger.info("Caching %d chart matrices from processedX ...", len(needed))
        for i in needed:
            mat = pe._matrix_from_item(self._x_raw[i])
            if mat is not None:
                self._matrix_cache[i] = mat


class ClusterBacktestEngine(pbl.BacktestEngine):
    """Portfolio engine using cluster-routed specialist predictions."""

    def __init__(
        self,
        config: pbl.BacktestConfig,
        router: ClusterRouterLibrary,
        cluster_cfg: ClusterBacktestConfig,
    ) -> None:
        super().__init__(config)
        self.router = router
        self.cluster_cfg = cluster_cfg
        self._trade_meta: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def run(self) -> Dict[str, Any]:
        logger = logging.getLogger("cluster_backtest")
        start_date = pd.to_datetime(self.config.from_date)
        end_date = pd.to_datetime(self.config.to_date)
        all_trading_days = pd.bdate_range(start=start_date, end=end_date).tolist()
        all_trading_days = [d for d in all_trading_days if self._is_trading_day(d)]
        if not all_trading_days:
            raise RuntimeError("No trading days in range")

        # Warm matrix cache for all ticker-days we might need
        needed_idx: List[int] = []
        for d in all_trading_days:
            asof = d.strftime("%Y-%m-%d")
            for ticker in self.config.tickers:
                idx = self.router.lookup.get((ticker.upper(), asof))
                if idx is not None:
                    needed_idx.append(idx)
        self.router.preload_matrices_for_indices(needed_idx)

        batch_size = self.config.prediction_batch_days
        if batch_size <= 0:
            batch_size = len(all_trading_days)

        total_days = len(all_trading_days)
        batch_number = 1
        day_cursor = 0

        while day_cursor < total_days:
            if batch_number > 1 and self.config.multiple_batch:
                if self.available_cash <= 0 and not self.active_positions:
                    logger.info("Stopping early: no cash and no positions")
                    break

            batch_end = min(day_cursor + batch_size, total_days)
            batch_days = all_trading_days[day_cursor:batch_end]
            day_cursor = batch_end

            logger.info(
                "Batch %d: days %d-%d of %d — cluster-routed predictions",
                batch_number,
                day_cursor - len(batch_days) + 1,
                day_cursor,
                total_days,
            )

            self._prediction_cache = {}
            hits = 0
            for d in batch_days:
                asof = d.strftime("%Y-%m-%d")
                for ticker in self.config.tickers:
                    result = self.router.get_prediction(ticker, asof)
                    self._prediction_cache[(ticker, asof)] = result
                    if result.get("success"):
                        hits += 1
                        meta: Dict[str, Any] = {
                            "clusterId": result.get("cluster_id"),
                            "clusterCosine": result.get("cluster_cosine"),
                            "specialist": result.get("specialist"),
                            "ensembleMode": result.get("ensemble_mode"),
                        }
                        if result.get("top_clusters"):
                            meta["topClusters"] = result["top_clusters"]
                        if result.get("vote"):
                            meta["vote"] = result["vote"]
                        self._trade_meta[(ticker, asof)] = meta

            logger.info(
                "  Routed hits: %d / %d ticker-days",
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
            extra = self._trade_meta.get((t.ticker, t.entryDate))
            if extra:
                row.update(extra)
            trades_out.append(row)

        return {
            "success": True,
            "trades": trades_out,
            "performance": performance,
            "equityHistory": self.equity_history,
            "clusterStats": dict(self.router.stats),
            "specialists": dict(self.router.checkpoint_paths),
            "config": {
                "mode": (
                    "cluster_routed"
                    if self.cluster_cfg.ensemble_mode == "single"
                    else f"cluster_ensemble_{self.cluster_cfg.ensemble_mode}"
                ),
                "project": self.cluster_cfg.project,
                "cluster_file": self.cluster_cfg.cluster_file,
                "model_arch": self.cluster_cfg.model_arch,
                "k": self.router.k,
                "ensemble_mode": self.cluster_cfg.ensemble_mode,
                "top_k": self.cluster_cfg.top_k,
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


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cluster-routed specialist portfolio backtest")
    p.add_argument("--project", default="basic5D-5")
    p.add_argument(
        "--cluster-file",
        default=None,
        help="processedCluster.npz (default: clusters/k10_all under project)",
    )
    p.add_argument(
        "--models-dir",
        default=None,
        help="Directory of specialist checkpoints (default: mlChart/models/5 Days)",
    )
    p.add_argument(
        "--model-arch",
        default="model",
        choices=["model", "improved", "multiscale", "hermes", "hermesfocal"],
        help="Specialist architecture to resolve (default: model / base)",
    )
    p.add_argument("--tickers", help="Comma-separated tickers")
    p.add_argument("--tickers-file", default=None)
    p.add_argument("--from-date", required=True)
    p.add_argument("--to-date", required=True)
    p.add_argument("--holding-period-days", type=int, default=7)
    p.add_argument("--strategy-type", choices=["long", "short", "long_short"], default="long")
    p.add_argument("--confidence-threshold", type=float, default=0.58)
    p.add_argument(
        "--ensemble-mode",
        default="single",
        choices=list(ENSEMBLE_MODES),
        help=(
            "single=nearest specialist; majority=>=2/top-K confident Up; "
            "at_least_one=>=1 confident Up; "
            "at_least_one_no_down=>=1 confident Up and no confident Down"
        ),
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of nearest cluster specialists to query (ensemble modes; default 3)",
    )
    p.add_argument("--starting-capital", type=float, default=10000.0)
    p.add_argument("--max-allocation-pct", type=float, default=20.0)
    p.add_argument("--multiple-batch", action="store_true")
    p.add_argument("--allocation-type", choices=["fixed", "custom"], default="fixed")
    p.add_argument("--custom-allocations", default=None)
    p.add_argument("--position-limit-type", choices=["unlimited", "limited"], default="unlimited")
    p.add_argument("--max-positions-per-day", type=int, default=None)
    p.add_argument("--use-next-day-open", action="store_true")
    p.add_argument("--price-workers", type=int, default=4)
    p.add_argument("--prediction-batch-days", type=int, default=0)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    p.add_argument("--no-report", action="store_true")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def build_config(args: argparse.Namespace, tickers: List[str]) -> pbl.BacktestConfig:
    custom = json.loads(args.custom_allocations) if args.custom_allocations else None
    return pbl.BacktestConfig(
        mode="5d",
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
        custom_allocations=custom,
        prediction_workers=1,
        price_workers=args.price_workers,
        model_arch=args.model_arch,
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
    logger = logging.getLogger("cluster_backtest")

    tickers = pbl.collect_tickers(args.tickers, args.tickers_file)
    if not tickers and args.tickers_file is None and not args.tickers:
        tickers = pbl.collect_tickers(None, str(APP_DIR / "scripts" / "tickers.txt"))
    if not tickers:
        raise SystemExit("No tickers provided")

    project_dir = resolve_project_dir(args.project)
    cluster_file = Path(
        args.cluster_file
        or (project_dir / "clusters" / "k10_all" / "processedCluster.npz")
    )
    if not cluster_file.is_file():
        raise SystemExit(f"Cluster file not found: {cluster_file}")

    if args.models_dir:
        models_dir = Path(args.models_dir)
    else:
        models_dir = Path(AppFolderPath.mlChart.models) / "5 Days"

    data = np.load(cluster_file, allow_pickle=True)
    k = int(data["k"]) if "k" in data.files else int(np.asarray(data["centroids"]).shape[0])
    specialists = resolve_specialist_checkpoints(models_dir, args.project, k, args.model_arch)
    if len(specialists) < k:
        missing = sorted(set(range(k)) - set(specialists))
        raise SystemExit(
            f"Need checkpoints for all {k} clusters ({args.model_arch}). Missing: {missing}. "
            f"Found {len(specialists)} under {models_dir}"
        )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    cluster_cfg = ClusterBacktestConfig(
        project=args.project,
        cluster_file=str(cluster_file),
        models_dir=str(models_dir),
        model_arch=args.model_arch,
        device=str(device),
        ensemble_mode=args.ensemble_mode,
        top_k=args.top_k,
        confidence_threshold=args.confidence_threshold,
    )
    router = ClusterRouterLibrary(
        project_dir=project_dir,
        cluster_file=cluster_file,
        specialist_paths=specialists,
        device=device,
        model_arch=args.model_arch,
        ensemble_mode=args.ensemble_mode,
        top_k=args.top_k,
        confidence_threshold=args.confidence_threshold,
        logger=logger,
    )
    engine = ClusterBacktestEngine(build_config(args, tickers), router, cluster_cfg)
    result = engine.run()

    results_dir = SCRIPTS_DIR / "backtest_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_tag = args.ensemble_mode if args.ensemble_mode != "single" else "single"
    filename = (
        f"cluster_backtest_{ts}_{len(tickers)}t_{args.from_date}_{args.to_date}"
        f"_{mode_tag}_k{args.top_k}.json"
        .replace(":", "")
        .replace(" ", "_")
    )
    filepath = results_dir / filename
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    logger.info("Results saved to %s", filepath)
    logger.info("Cluster stats: %s", json.dumps(result.get("clusterStats", {})))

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

    perf = result.get("performance", {})
    print(json.dumps({
        "resultsFile": str(filepath),
        "performance": {
            "totalReturnPct": perf.get("totalReturnPct"),
            "winRate": perf.get("winRate"),
            "totalTrades": perf.get("totalTrades"),
            "sharpeRatio": perf.get("sharpeRatio"),
            "maxDrawdown": perf.get("maxDrawdown"),
        },
        "clusterStats": result.get("clusterStats"),
        "specialists": result.get("specialists"),
    }, indent=2))


if __name__ == "__main__":
    main()
