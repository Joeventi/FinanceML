#!/usr/bin/env python3
"""
Cluster chart embeddings (MiniBatch K-Means) and save assignment + centroids.

Every chart is clustered unless both --min-pct and --max-pct are set. With that
optional band, charts whose peak absolute future move falls outside it get
cluster_id = -1.

Universal processedX is NOT copied — train with:
  train_model.py --cluster-file .../processedCluster.npz --cluster-id N

Example:
    python app/scripts/process_clusters.py --project basic5D-5 --k 10
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.cluster import MiniBatchKMeans

SCRIPT_PATH = Path(__file__).resolve()
APP_DIR = SCRIPT_PATH.parents[1]
REPO_ROOT = APP_DIR.parent

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from commonPyLib.helpers.file import AppFolderPath  # noqa: E402
from src.mlResolver.processedShards import load_processed_change  # noqa: E402

UNASSIGNED = -1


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


def peak_abs_pct(change_mat: np.ndarray) -> np.ndarray:
    """peak_abs = max(|day1|, ..., |dayH|) per row — same rule as find_breaking_points."""
    arr = np.asarray(change_mat, dtype=np.float64)
    if arr.ndim == 1:
        return np.abs(arr)
    return np.max(np.abs(arr), axis=1)


def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    out = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return out / norms


def fit_minibatch_kmeans(
    emb_mmap: np.ndarray,
    fit_indices: np.ndarray,
    k: int,
    batch_size: int,
    max_iter: int,
    random_state: int,
    reassignment_ratio: float,
    logger: Any,
) -> Tuple[MiniBatchKMeans, np.ndarray]:
    """Fit on filtered rows via mini-batches pulled from memmap; return model + labels for fit_indices."""
    n_fit = int(len(fit_indices))
    if n_fit < k:
        raise ValueError(f"Only {n_fit} filtered samples but k={k}")

    batch_size = max(k * 2, min(batch_size, n_fit))
    logger.info(
        "Fitting MiniBatchKMeans: n_fit=%s k=%s batch_size=%s max_iter=%s",
        f"{n_fit:,}",
        k,
        batch_size,
        max_iter,
    )

    km = MiniBatchKMeans(
        n_clusters=k,
        batch_size=batch_size,
        max_iter=max_iter,
        random_state=random_state,
        reassignment_ratio=reassignment_ratio,
        n_init="auto",
        verbose=0,
    )

    # Several shuffled passes over fit indices
    rng = np.random.RandomState(random_state)
    order = fit_indices.copy()
    n_batches = 0
    for epoch in range(max(1, max_iter)):
        rng.shuffle(order)
        for start in range(0, n_fit, batch_size):
            idx = order[start : start + batch_size]
            block = np.asarray(emb_mmap[idx], dtype=np.float32)
            km.partial_fit(block)
            n_batches += 1
        if (epoch + 1) % 5 == 0 or epoch == 0:
            logger.info("  partial_fit epoch %d/%d (%d batches so far)", epoch + 1, max_iter, n_batches)

    # Assign labels for all fit indices in chunks
    labels = np.empty(n_fit, dtype=np.int32)
    pred_batch = max(batch_size, 50_000)
    for start in range(0, n_fit, pred_batch):
        idx = fit_indices[start : start + pred_batch]
        block = np.asarray(emb_mmap[idx], dtype=np.float32)
        labels[start : start + len(idx)] = km.predict(block).astype(np.int32)
        if (start // pred_batch) % 10 == 0:
            logger.info("  assigned %s / %s", f"{min(start + pred_batch, n_fit):,}", f"{n_fit:,}")

    return km, labels


def write_report(
    out_csv: Path,
    k: int,
    cluster_id_full: np.ndarray,
    peak_abs: np.ndarray,
    last_pct: np.ndarray,
    min_train_size: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for c in range(k):
        mask = cluster_id_full == c
        count = int(np.sum(mask))
        if count == 0:
            up = down = 0
            up_rate = 0.0
            med_peak = mean_peak = 0.0
        else:
            last = last_pct[mask]
            up = int(np.sum(last > 0))
            down = int(np.sum(last < 0))
            up_rate = up / count if count else 0.0
            peaks = peak_abs[mask]
            med_peak = float(np.median(peaks))
            mean_peak = float(np.mean(peaks))
        rows.append({
            "cluster_id": c,
            "count": count,
            "up": up,
            "down": down,
            "up_rate": round(up_rate, 4),
            "median_peak_abs_pct": round(med_peak, 4),
            "mean_peak_abs_pct": round(mean_peak, 4),
            "too_small": count < min_train_size,
        })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["cluster_id"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run_cluster(
    project: str,
    k: int,
    min_pct: float,
    max_pct: float,
    min_train_size: int,
    batch_size: int,
    max_iter: int,
    random_state: int,
    reassignment_ratio: float,
    max_samples: Optional[int],
    no_pct_filter: bool = False,
) -> Path:
    logger = __import__("logging").getLogger("process_clusters")
    project_dir = resolve_project_dir(project)
    emb_path = project_dir / "processedEmbedding.npy"
    pred_path = project_dir / "processedPredictions.npz"

    for p in (emb_path, pred_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required file: {p}")

    if no_pct_filter:
        out_dir = project_dir / "clusters" / f"k{k}_all"
    else:
        out_dir = project_dir / "clusters" / f"k{k}_t{_pct_tag(min_pct)}-{_pct_tag(max_pct)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading predictions names from %s", pred_path)
    pred = np.load(pred_path, allow_pickle=True)
    names = pred["names"]
    n = len(names)
    if max_samples is not None:
        n = min(n, int(max_samples))
        names = names[:n]

    logger.info("Loading change matrix (%d rows) ...", n)
    change = load_processed_change(project_dir=project_dir)
    change_view = np.asarray(change[:n], dtype=np.float64)
    peak = peak_abs_pct(change_view)
    last_pct = change_view[:, -1].astype(np.float32) if change_view.ndim == 2 else change_view.astype(np.float32)

    if no_pct_filter:
        fit_indices = np.arange(n, dtype=np.int64)
        logger.info("No peak-%% filter: using all %s charts", f"{n:,}")
        min_pct = float("nan")
        max_pct = float("nan")
    else:
        in_band = (peak >= float(min_pct)) & (peak <= float(max_pct))
        fit_indices = np.flatnonzero(in_band).astype(np.int64)
        logger.info(
            "Filter peak_abs in [%.3g%%, %.3g%%]: %s / %s (%.1f%%)",
            min_pct,
            max_pct,
            f"{len(fit_indices):,}",
            f"{n:,}",
            100.0 * len(fit_indices) / max(n, 1),
        )
    if len(fit_indices) < k:
        raise RuntimeError(f"Not enough filtered samples ({len(fit_indices)}) for k={k}")

    logger.info("Memmapping embeddings %s", emb_path)
    emb = np.load(emb_path, mmap_mode="r")
    if emb.shape[0] < n:
        raise ValueError(f"Embedding rows {emb.shape[0]} < n={n}")

    t0 = time.time()
    km, fit_labels = fit_minibatch_kmeans(
        emb,
        fit_indices,
        k=k,
        batch_size=batch_size,
        max_iter=max_iter,
        random_state=random_state,
        reassignment_ratio=reassignment_ratio,
        logger=logger,
    )
    elapsed = time.time() - t0

    cluster_id = np.full(n, UNASSIGNED, dtype=np.int32)
    cluster_id[fit_indices] = fit_labels

    centroids = l2_normalize_rows(km.cluster_centers_)
    # Approximate inertia on a sample of fit set
    sample_n = min(100_000, len(fit_indices))
    sample_idx = fit_indices[:: max(1, len(fit_indices) // sample_n)][:sample_n]
    sample_block = np.asarray(emb[sample_idx], dtype=np.float32)
    sample_lab = cluster_id[sample_idx]
    inertia_approx = float(
        np.sum((sample_block - centroids[sample_lab]) ** 2)
    )

    npz_path = out_dir / "processedCluster.npz"
    np.savez_compressed(
        npz_path,
        names=names,
        cluster_id=cluster_id,
        centroids=centroids,
        fit_indices=fit_indices,
        peak_abs_pct=peak.astype(np.float32),
        k=np.int32(k),
        min_pct=np.float32(min_pct),
        max_pct=np.float32(max_pct),
        unassigned=np.int32(UNASSIGNED),
        inertia_approx=np.float64(inertia_approx),
    )

    report_rows = write_report(
        out_dir / "cluster_report.csv",
        k,
        cluster_id,
        peak,
        last_pct,
        min_train_size,
    )
    assigned = int(np.sum(cluster_id >= 0))
    too_small = sum(1 for r in report_rows if r["too_small"])
    meta = {
        "project": project,
        "k": k,
        "min_pct": None if no_pct_filter else min_pct,
        "max_pct": None if no_pct_filter else max_pct,
        "no_pct_filter": bool(no_pct_filter),
        "filter_rule": (
            "none (all charts)"
            if no_pct_filter
            else "peak_abs = max(|day1|,...,|dayH|) within [min_pct, max_pct]"
        ),
        "total_rows": n,
        "assigned_rows": assigned,
        "unassigned_rows": n - assigned,
        "min_train_size": min_train_size,
        "clusters_too_small": too_small,
        "embedding": str(emb_path),
        "predictions": str(pred_path),
        "change": str(project_dir / "processedFiles"),
        "output": str(npz_path),
        "centroids_shape": list(centroids.shape),
        "batch_size": batch_size,
        "max_iter": max_iter,
        "random_state": random_state,
        "elapsed_sec": round(elapsed, 2),
        "inertia_approx_sample": inertia_approx,
        "clusters": report_rows,
    }
    meta_path = out_dir / "processedCluster.meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info("Wrote %s", npz_path)
    logger.info("Wrote %s", meta_path)
    logger.info(
        "Assigned %s charts into %d clusters (%d too_small < %d). Elapsed %.1fs",
        f"{assigned:,}",
        k,
        too_small,
        min_train_size,
        elapsed,
    )
    for r in report_rows:
        logger.info(
            "  c%02d: count=%s up_rate=%.1f%% too_small=%s",
            r["cluster_id"],
            f"{r['count']:,}",
            100.0 * r["up_rate"],
            r["too_small"],
        )
    return out_dir


def _pct_tag(value: float) -> str:
    return str(value).replace(".", "p")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cluster embeddings. Every chart is included unless a peak-move band is set.")
    p.add_argument("--project", default="basic5D-5")
    p.add_argument("--k", type=int, required=True, help="Number of clusters (user-chosen)")
    p.add_argument(
        "--min-pct",
        type=float,
        default=None,
        help="Optional min peak |change| %% to include. Must be paired with --max-pct. "
        "Omit both to cluster every chart.",
    )
    p.add_argument(
        "--max-pct",
        type=float,
        default=None,
        help="Optional max peak |change| %% to include. Must be paired with --min-pct.",
    )
    p.add_argument(
        "--no-pct-filter",
        action="store_true",
        help="Cluster every chart. This is the default when --min-pct and --max-pct are omitted. "
        "Output folder: clusters/k{K}_all",
    )
    p.add_argument("--min-train-size", type=int, default=20000, help="Flag clusters smaller than this")
    p.add_argument("--batch-size", type=int, default=10000)
    p.add_argument("--max-iter", type=int, default=20, help="Passes over filtered data for partial_fit")
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--reassignment-ratio", type=float, default=0.01)
    p.add_argument("--max-samples", type=int, default=None, help="Smoke-test row cap")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    import logging

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    if args.k < 2:
        raise SystemExit("--k must be >= 2")
    band_requested = args.min_pct is not None or args.max_pct is not None
    if band_requested and (args.min_pct is None or args.max_pct is None):
        raise SystemExit("--min-pct and --max-pct must be set together")
    if band_requested and args.min_pct > args.max_pct:
        raise SystemExit("--min-pct must be <= --max-pct")
    no_pct_filter = args.no_pct_filter or not band_requested

    out = run_cluster(
        project=args.project,
        k=args.k,
        min_pct=args.min_pct if args.min_pct is not None else float("nan"),
        max_pct=args.max_pct if args.max_pct is not None else float("nan"),
        min_train_size=args.min_train_size,
        batch_size=args.batch_size,
        max_iter=args.max_iter,
        random_state=args.random_state,
        reassignment_ratio=args.reassignment_ratio,
        max_samples=args.max_samples,
        no_pct_filter=no_pct_filter,
    )
    print(json.dumps({"ok": True, "out_dir": str(out)}, indent=2))


if __name__ == "__main__":
    main()
