#!/usr/bin/env python3
"""
Pack cluster centroids + specialist checkpoints into one ClusterEnsemble .pt.

Also supports loading the ensemble and predicting:
  embedding (or precomputed vec) → nearest centroid → specialist → Up/Down

Export example:
    python app/scripts/export_cluster_ensemble.py \\
        --project basic5D-5 \\
        --cluster-file app/files/mlChart/devProject/basic5D-5/clusters/k10_all/processedCluster.npz \\
        --model-arch model \\
        --router-checkpoint "app/files/mlChart/models/5 Days/5D (28 Oct 2025).pt"

Load / predict example:
    from export_cluster_ensemble import ClusterEnsemble
    ens = ClusterEnsemble.load(".../ClusterEnsemble-basic5D-5-k10_all.pt")
    out = ens.predict_matrix(matrix_2d)  # or ens.predict_embedding(vec)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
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
import process_embeddings as pe  # noqa: E402
from cluster_backtest import resolve_project_dir, resolve_specialist_checkpoints  # noqa: E402

ENSEMBLE_FORMAT = "cluster_ensemble_v1"
CLASS_NAMES = ("Up", "Down")


def _l2_normalize_np(mat: np.ndarray) -> np.ndarray:
    out = np.asarray(mat, dtype=np.float32)
    if out.ndim == 1:
        n = float(np.linalg.norm(out))
        return out / max(n, 1e-8)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(norms, 1e-8)


def export_ensemble(
    project: str,
    cluster_file: Path,
    models_dir: Path,
    model_arch: str,
    out_path: Path,
    router_checkpoint: Optional[Path],
    device: torch.device,
) -> Path:
    logger = logging.getLogger("export_cluster_ensemble")

    data = np.load(cluster_file, allow_pickle=True)
    centroids = _l2_normalize_np(data["centroids"])
    k = int(data["k"]) if "k" in data.files else int(centroids.shape[0])
    min_pct = float(data["min_pct"]) if "min_pct" in data.files else None
    max_pct = float(data["max_pct"]) if "max_pct" in data.files else None
    if min_pct is not None and np.isnan(min_pct):
        min_pct = None
    if max_pct is not None and np.isnan(max_pct):
        max_pct = None

    specialists = resolve_specialist_checkpoints(models_dir, project, k, model_arch)
    missing = sorted(set(range(k)) - set(specialists))
    if missing:
        raise FileNotFoundError(f"Missing specialist checkpoints for clusters: {missing}")

    specialist_state: Dict[str, Dict[str, torch.Tensor]] = {}
    specialist_sources: Dict[str, str] = {}
    specialist_configs: Dict[str, Any] = {}

    for cid, path in sorted(specialists.items()):
        logger.info("Loading c%02d <- %s", cid, path.name)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
            raise ValueError(f"Unexpected checkpoint format: {path}")
        specialist_state[str(cid)] = ckpt["model_state_dict"]
        specialist_sources[str(cid)] = str(path)
        specialist_configs[str(cid)] = {
            "model_config": ckpt.get("model_config") or {},
            "best_val_loss": ckpt.get("best_val_loss"),
            "epoch": ckpt.get("epoch"),
        }

    router_state = None
    router_config: Dict[str, Any] = {}
    router_source = None
    if router_checkpoint is not None:
        if not router_checkpoint.is_file():
            raise FileNotFoundError(router_checkpoint)
        logger.info("Loading router embedding model <- %s", router_checkpoint)
        rckpt = torch.load(router_checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(rckpt, dict) or "model_state_dict" not in rckpt:
            raise ValueError(f"Unexpected router checkpoint format: {router_checkpoint}")
        router_state = rckpt["model_state_dict"]
        router_config = rckpt.get("model_config") or {}
        router_source = str(router_checkpoint)

    payload: Dict[str, Any] = {
        "format": ENSEMBLE_FORMAT,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project": project,
        "k": k,
        "model_arch": model_arch,
        "class_names": list(CLASS_NAMES),
        "centroids": torch.from_numpy(centroids.copy()),
        "embedding_dim": int(centroids.shape[1]),
        "embedding_pipeline": "cnn -> adaptive_avg_pool(2,4) -> flatten -> l2_normalize",
        "specialist_state_dicts": specialist_state,
        "specialist_sources": specialist_sources,
        "specialist_configs": specialist_configs,
        "router_state_dict": router_state,
        "router_config": router_config,
        "router_source": router_source,
        "cluster_file": str(cluster_file),
        "cluster_meta": {
            "min_pct": min_pct,
            "max_pct": max_pct,
            "no_pct_filter": min_pct is None and max_pct is None,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")
    meta = {
        "format": ENSEMBLE_FORMAT,
        "output": str(out_path),
        "project": project,
        "k": k,
        "model_arch": model_arch,
        "embedding_dim": int(centroids.shape[1]),
        "specialist_sources": specialist_sources,
        "router_source": router_source,
        "cluster_file": str(cluster_file),
        "cluster_meta": payload["cluster_meta"],
        "bytes": out_path.stat().st_size,
        "created_utc": payload["created_utc"],
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    logger.info("Wrote %s (%.1f MB)", out_path, out_path.stat().st_size / 1e6)
    logger.info("Wrote %s", meta_path)
    return out_path


class ClusterEnsemble:
    """Load a ClusterEnsemble .pt and route predictions to specialists."""

    def __init__(
        self,
        payload: Dict[str, Any],
        device: Optional[torch.device] = None,
    ) -> None:
        if payload.get("format") != ENSEMBLE_FORMAT:
            raise ValueError(f"Unsupported ensemble format: {payload.get('format')}")

        self.device = device or torch.device("cpu")
        self.project = str(payload["project"])
        self.k = int(payload["k"])
        self.model_arch = str(payload["model_arch"])
        self.class_names = tuple(payload.get("class_names") or CLASS_NAMES)
        self.embedding_dim = int(payload["embedding_dim"])
        self.centroids = _l2_normalize_np(payload["centroids"].detach().cpu().numpy())
        self.specialist_sources = dict(payload.get("specialist_sources") or {})
        self.router_source = payload.get("router_source")
        self.cluster_meta = dict(payload.get("cluster_meta") or {})

        self.specialists: Dict[int, nn.Module] = {}
        states: Dict[str, Any] = payload["specialist_state_dicts"]
        for key, state in states.items():
            cid = int(key)
            model = pe.build_model(self.model_arch, is_20d=False)
            model.load_state_dict(state)
            model.to(self.device)
            model.eval()
            self.specialists[cid] = model
        if len(self.specialists) != self.k:
            raise ValueError(
                f"Expected {self.k} specialists, loaded {len(self.specialists)}"
            )

        self.router: Optional[nn.Module] = None
        if payload.get("router_state_dict") is not None:
            rstate = payload["router_state_dict"]
            rtype, is_20d = pe.infer_model_type_from_state(rstate)
            self.router = pe.build_model(rtype, is_20d=is_20d)
            self.router.load_state_dict(rstate)
            self.router.to(self.device)
            self.router.eval()

    @classmethod
    def load(cls, path: str | Path, device: Optional[torch.device] = None) -> "ClusterEnsemble":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid ensemble file: {path}")
        return cls(payload, device=device)

    def nearest_cluster(self, embedding: np.ndarray) -> Tuple[int, float]:
        vec = _l2_normalize_np(np.asarray(embedding, dtype=np.float32).reshape(-1))
        if vec.shape[0] != self.embedding_dim:
            raise ValueError(
                f"Embedding dim {vec.shape[0]} != ensemble dim {self.embedding_dim}"
            )
        sims = self.centroids @ vec
        cid = int(np.argmax(sims))
        return cid, float(sims[cid])

    def embed_matrix(self, matrix: np.ndarray) -> np.ndarray:
        if self.router is None:
            raise RuntimeError(
                "No router model in ensemble; pass a precomputed embedding "
                "or re-export with --router-checkpoint"
            )
        mat = np.asarray(matrix, dtype=np.float32)
        if mat.ndim == 3 and mat.shape[0] == 1:
            mat = mat.squeeze(0)
        x = pe.prepare_batch_input([mat], is_20d=False).to(self.device)
        with torch.no_grad():
            feat = pe.extract_features(self.router, x)
        return feat[0].detach().cpu().numpy().astype(np.float32)

    def predict_embedding(self, embedding: np.ndarray) -> Dict[str, Any]:
        cid, cosine = self.nearest_cluster(embedding)
        # Prediction needs a chart matrix — embedding-only path returns routing only
        return {
            "cluster_id": cid,
            "cluster_cosine": round(cosine, 4),
            "success": False,
            "error": "embedding_only_use_predict_matrix",
        }

    def predict_matrix(self, matrix: np.ndarray, embedding: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Route by embedding (provided or computed via router), then specialist predict.
        """
        if embedding is None:
            embedding = self.embed_matrix(matrix)
        cid, cosine = self.nearest_cluster(embedding)
        model = self.specialists[cid]
        mat = np.asarray(matrix, dtype=np.float32)
        if mat.ndim == 3 and mat.shape[0] == 1:
            mat = mat.squeeze(0)
        x = pe.prepare_batch_input([mat], is_20d=False).to(self.device)
        with torch.no_grad():
            logits = model(x)
            probs = F.softmax(logits, dim=1)[0]
            up_p = float(probs[0].item())
            down_p = float(probs[1].item())
        decision = "Up" if up_p >= down_p else "Down"
        return {
            "success": True,
            "decision": decision,
            "confidence": max(up_p, down_p),
            "probs": {"Up": up_p, "Down": down_p},
            "cluster_id": cid,
            "cluster_cosine": round(cosine, 4),
            "specialist_source": self.specialist_sources.get(str(cid)),
        }


class ClusterEnsembleModule(nn.Module):
    """Drop-in torch module for portfolio_backtest_local: forward(x) -> 2-class logits.

    Softmax of the returned logits matches specialist P(Up)/P(Down).
    """

    def __init__(self, ensemble: ClusterEnsemble) -> None:
        super().__init__()
        self.ensemble = ensemble

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if x.ndim == 3:
            x = x.unsqueeze(1)
        rows: List[List[float]] = []
        for i in range(int(x.shape[0])):
            mat = x[i].detach().cpu().numpy()
            if mat.ndim == 3:
                mat = mat[0]
            pred = self.ensemble.predict_matrix(mat)
            up_p = float(pred["probs"]["Up"])
            down_p = float(pred["probs"]["Down"])
            rows.append([math.log(max(up_p, 1e-12)), math.log(max(down_p, 1e-12))])
        return torch.tensor(rows, dtype=torch.float32, device=x.device)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export ClusterEnsemble .pt (centroids + specialists)")
    p.add_argument("--project", default="basic5D-5")
    p.add_argument(
        "--cluster-file",
        default=None,
        help="processedCluster.npz (default: clusters/k10_all under project)",
    )
    p.add_argument(
        "--models-dir",
        default=None,
        help="Specialist checkpoint directory (default: mlChart/models/5 Days)",
    )
    p.add_argument(
        "--model-arch",
        default="model",
        choices=["model", "improved", "multiscale", "hermes", "hermesfocal"],
    )
    p.add_argument(
        "--router-checkpoint",
        default=None,
        help="Optional global model used to embed live charts (recommended)",
    )
    p.add_argument(
        "--output",
        default=None,
        help="Output .pt path (default: models/5 Days/ClusterEnsemble-{project}-k{K}_....pt)",
    )
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    p.add_argument("--smoke-predict", action="store_true", help="After export, load and route a zero embedding")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logger = logging.getLogger("export_cluster_ensemble")

    project_dir = resolve_project_dir(args.project)
    cluster_file = Path(
        args.cluster_file or (project_dir / "clusters" / "k10_all" / "processedCluster.npz")
    )
    if not cluster_file.is_file():
        raise SystemExit(f"Cluster file not found: {cluster_file}")

    if args.models_dir:
        models_dir = Path(args.models_dir)
    else:
        models_dir = Path(AppFolderPath.mlChart.models) / "5 Days"

    data = np.load(cluster_file, allow_pickle=True)
    k = int(data["k"]) if "k" in data.files else int(np.asarray(data["centroids"]).shape[0])
    cluster_tag = cluster_file.parent.name  # e.g. k10_all

    if args.output:
        out_path = Path(args.output)
    else:
        out_path = models_dir / f"ClusterEnsemble-{args.project}-{cluster_tag}.pt"

    router = Path(args.router_checkpoint) if args.router_checkpoint else None
    # Auto-pick Oct 2025 base checkpoint if present and user did not pass one
    if router is None:
        default_router = models_dir / "5D (28 Oct 2025).pt"
        if default_router.is_file():
            router = default_router
            logger.info("Using default router checkpoint: %s", router)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    export_ensemble(
        project=args.project,
        cluster_file=cluster_file,
        models_dir=models_dir,
        model_arch=args.model_arch,
        out_path=out_path,
        router_checkpoint=router,
        device=device,
    )

    if args.smoke_predict:
        ens = ClusterEnsemble.load(out_path, device=device)
        # Routing smoke: random unit embedding
        rng = np.random.RandomState(0)
        vec = rng.randn(ens.embedding_dim).astype(np.float32)
        cid, cos = ens.nearest_cluster(vec)
        logger.info("Smoke route: cluster=%d cosine=%.4f specialists=%d router=%s",
                    cid, cos, len(ens.specialists), ens.router is not None)
        if ens.router is not None:
            fake = np.zeros((32, 15), dtype=np.float32)
            pred = ens.predict_matrix(fake)
            logger.info("Smoke predict_matrix: %s", pred)

    print(json.dumps({"ok": True, "output": str(out_path), "k": k}, indent=2))


if __name__ == "__main__":
    main()
