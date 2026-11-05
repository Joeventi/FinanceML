#!/usr/bin/env python3
"""
Export model embedding vectors for processed charts (processedEmbedding.npy).

Pipeline (5D base Model):
  chart image -> CNN conv layers -> final feature map
  -> adaptive average pool (2x4) -> flatten -> L2 normalize -> embedding

Usage:
    python app/scripts/process_embeddings.py \
        --project basic5D-5 \
        --checkpoint "app/files/mlChart/models/5 Days/5D (28 Oct 2025).pt"

    python app/scripts/process_embeddings.py \
        --project basic5D-5 \
        --checkpoint "app/files/mlChart/models/5 Days/5D (28 Oct 2025).pt" \
        --max-samples 5000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

SCRIPT_PATH = Path(__file__).resolve()
APP_DIR = SCRIPT_PATH.parents[1]
REPO_ROOT = APP_DIR.parent

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from commonPyLib.helpers.file import AppFolderPath  # noqa: E402
from commonPyLib.mlChart.models import Model, Model20d  # noqa: E402
from commonPyLib.mlChart.newModels import ImprovedModel, MultiScaleModel  # noqa: E402
from commonPyLib.mlChart.hermes_models import HermesAttentionModel, HermesFocalModel  # noqa: E402
from src.mlResolver.processedShards import load_processed_x  # noqa: E402


def build_model(model_type: str, is_20d: bool = False) -> torch.nn.Module:
    key = model_type.lower().strip()
    if key in {"model", "5d", "base"} or (not key and not is_20d):
        return Model()
    if key in {"model20d", "20d", "base20d"} or is_20d:
        return Model20d()
    if key in {"improved", "improvedmodel"}:
        return ImprovedModel()
    if key in {"multiscale", "multiscalemodel", "multi-scale", "multi_scale"}:
        return MultiScaleModel()
    if key in {"hermes", "hermesattention", "hermesattentionmodel", "hermes_attention"}:
        return HermesAttentionModel()
    if key in {"hermesfocal", "hermesfocalmodel", "hermes_focal"}:
        return HermesFocalModel()
    raise ValueError(f"Unknown model type: {model_type}")


def infer_model_type_from_state(state_dict: dict) -> Tuple[str, bool]:
    keys = list(state_dict.keys())
    if any(k.startswith("stem.") or k.startswith("block1.") for k in keys):
        if any(k.startswith("regressor.") for k in keys):
            return "hermes", False
        return "hermesfocal", False
    if any(k.startswith("branch1.") for k in keys):
        return "multiscale", False
    if any(k.startswith("conv3.") for k in keys):
        return "improved", False
    if any(k.startswith("layer1.") for k in keys):
        return "model20d", True
    if any(k.startswith("conv1.") for k in keys) or "conv1.Conv.weight" in keys:
        return "model", False
    return "model", False


def load_checkpoint_model(
    checkpoint_path: Path,
    device: torch.device,
    model_type: Optional[str] = None,
) -> Tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unexpected checkpoint format: {checkpoint_path}")

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    config = checkpoint.get("model_config", {}) or {}

    is_20d = bool(config.get("is_20d_model", False))
    resolved_type = model_type or infer_model_type_from_state(state_dict)[0]
    if config.get("is_20d_model"):
        is_20d = True

    model = build_model(resolved_type, is_20d=is_20d)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, config


def l2_normalize_rows(t: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    norms = torch.norm(t, p=2, dim=1, keepdim=True).clamp_min(eps)
    return t / norms


# Adaptive pool target for 5D base Model embeddings (2 x 4 spatial grid).
_EMBEDDING_POOL = nn.AdaptiveAvgPool2d((2, 4))


def extract_features(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """CNN feature map -> adaptive pool -> flatten -> L2-normalized embedding."""
    with torch.no_grad():
        if isinstance(model, Model):
            out = model.normalize(x)
            out = model.conv1(out)
            out = model.conv2(out)
            out = _EMBEDDING_POOL(out)
            out = out.flatten(1)
            return l2_normalize_rows(out)

        if isinstance(model, Model20d):
            out = x.reshape(-1, 1, 64, 60)
            out = model.layer1(out)
            out = model.layer2(out)
            out = model.layer3(out)
            out = _EMBEDDING_POOL(out)
            out = out.flatten(1)
            return l2_normalize_rows(out)

        if isinstance(model, ImprovedModel):
            out = model.normalize(x)
            out = model.conv1(out)
            out = model.conv2(out)
            out = model.conv3(out)
            out = _EMBEDDING_POOL(out)
            out = out.flatten(1)
            return l2_normalize_rows(out)

        if isinstance(model, MultiScaleModel):
            b1 = model.branch1(x)
            b2 = model.branch2(x)
            b3 = model.branch3(x)
            combined = torch.cat([b1, b2, b3], dim=1)
            features = model.shared_conv(combined)
            features = _EMBEDDING_POOL(features)
            features = features.flatten(1)
            return l2_normalize_rows(features)

        if isinstance(model, (HermesAttentionModel, HermesFocalModel)):
            out = model.stem(x)
            out = model.block1(out)
            out = model.block2(out)
            out = model.block3(out)
            out = model.global_pool(out)
            out = model.features(out)
            return l2_normalize_rows(out)

        raise TypeError(f"Unsupported model type: {type(model)}")


def _matrix_from_item(item: Any) -> Optional[np.ndarray]:
    if isinstance(item, (list, np.ndarray)) and len(item) >= 2:
        matrix = np.asarray(item[1], dtype=np.float32)
    else:
        matrix = np.asarray(item, dtype=np.float32)
    if matrix.ndim == 3 and matrix.shape[0] == 1:
        matrix = matrix.squeeze(0)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        return None
    return matrix


def prepare_batch_input(matrices: List[np.ndarray], is_20d: bool) -> torch.Tensor:
    stacked = np.stack(matrices, axis=0)
    if not is_20d:
        if stacked.ndim == 3:
            stacked = np.expand_dims(stacked, axis=1)
    return torch.tensor(stacked, dtype=torch.float32)


def load_ticker_whitelist(path: Optional[Path]) -> Optional[set[str]]:
    if not path:
        return None
    tickers = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            t = line.strip().upper()
            if t and not t.startswith("#"):
                tickers.add(t)
    return tickers


def export_embeddings(
    x_path: Path,
    checkpoint_path: Path,
    out_path: Path,
    batch_size: int,
    device: torch.device,
    model_type: Optional[str],
    max_samples: Optional[int],
    ticker_whitelist: Optional[set[str]],
    dtype: np.dtype,
    save_v2: bool,
    meta_out: Optional[Path],
    x_raw: Optional[np.ndarray] = None,
) -> None:
    if x_raw is None:
        x_raw = np.load(x_path, allow_pickle=True)
    total = len(x_raw)
    if max_samples is not None:
        total = min(total, max_samples)

    model, config = load_checkpoint_model(checkpoint_path, device, model_type)
    is_20d = bool(config.get("is_20d_model", isinstance(model, Model20d)))

    # Probe embedding dimension
    probe_matrix = None
    for i in range(min(total, len(x_raw))):
        probe_matrix = _matrix_from_item(x_raw[i])
        if probe_matrix is not None:
            break
    if probe_matrix is None:
        raise RuntimeError("No valid matrix found in processedX to probe embedding size")

    probe_batch = prepare_batch_input([probe_matrix], is_20d).to(device)
    embed_dim = int(extract_features(model, probe_batch).shape[1])

    out_path.parent.mkdir(parents=True, exist_ok=True)

    if save_v2:
        v2_entries: List[List[Any]] = []
        embed_rows: Optional[np.ndarray] = None
    else:
        embed_rows = np.lib.format.open_memmap(
            out_path,
            mode="w+",
            dtype=dtype,
            shape=(total, embed_dim),
        )
        v2_entries = None

    valid_count = 0
    skipped = 0
    start = time.time()

    batch_matrices: List[np.ndarray] = []
    batch_indices: List[int] = []

    def flush_batch() -> None:
        nonlocal valid_count
        if not batch_matrices:
            return
        feats = extract_features(model, prepare_batch_input(batch_matrices, is_20d).to(device))
        feats_np = feats.cpu().numpy().astype(dtype, copy=False)
        if not save_v2 and embed_rows is not None:
            # Zero rows stay zero (no L2 norm on skipped slots).
            norms = np.linalg.norm(feats_np, axis=1)
            zero_mask = norms < 1e-8
            if zero_mask.any():
                feats_np[zero_mask] = 0.0
        for j, idx in enumerate(batch_indices):
            if save_v2:
                item = x_raw[idx]
                name = str(item[0]) if isinstance(item, (list, np.ndarray)) and len(item) >= 1 else f"index_{idx}"
                v2_entries.append([name, feats_np[j]])
            else:
                embed_rows[idx] = feats_np[j]
        valid_count += len(batch_indices)
        batch_matrices.clear()
        batch_indices.clear()

    for i in range(total):
        item = x_raw[i]
        if ticker_whitelist:
            name = item[0] if isinstance(item, (list, np.ndarray)) and len(item) >= 1 else ""
            ticker = str(name).split("_")[0].upper() if name else ""
            if ticker not in ticker_whitelist:
                skipped += 1
                if not save_v2 and embed_rows is not None:
                    embed_rows[i] = 0
                continue

        matrix = _matrix_from_item(item)
        if matrix is None:
            skipped += 1
            if not save_v2 and embed_rows is not None:
                embed_rows[i] = 0
            continue

        batch_matrices.append(matrix)
        batch_indices.append(i)

        if len(batch_matrices) >= batch_size:
            flush_batch()

        if (i + 1) % 50000 == 0:
            elapsed = time.time() - start
            rate = (i + 1) / max(elapsed, 1e-6)
            print(f"  processed {i + 1:,}/{total:,} rows ({rate:,.0f}/s)")

    flush_batch()

    if save_v2:
        np.save(out_path, np.array(v2_entries, dtype=object), allow_pickle=True)
    else:
        embed_rows.flush()

    elapsed = time.time() - start
    meta = {
        "checkpoint": str(checkpoint_path),
        "processedX": str(x_path),
        "output": str(out_path),
        "total_rows": total,
        "valid_embeddings": valid_count,
        "skipped": skipped,
        "embedding_dim": embed_dim,
        "embedding_pipeline": "cnn -> adaptive_avg_pool(2,4) -> flatten -> l2_normalize",
        "dtype": str(dtype),
        "format": "v2" if save_v2 else "array",
        "is_20d_model": is_20d,
        "model_config": config,
        "elapsed_sec": round(elapsed, 2),
    }
    if meta_out:
        meta_out.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_out, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)

    print()
    print(f"Rows: {total:,}")
    print(f"Valid embeddings: {valid_count:,}")
    print(f"Skipped / zero-filled: {skipped:,}")
    print(f"Embedding dim: {embed_dim}")
    print(f"Output: {out_path}")
    if meta_out:
        print(f"Meta: {meta_out}")
    print(f"Elapsed: {elapsed:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export processedEmbedding.npy from a model checkpoint.")
    parser.add_argument("--project", type=str, default="basic5D-5")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--x-file", type=str, default=None, help="Override processedX path")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit rows for smoke tests")
    parser.add_argument("--ticker-file", type=str, default=None, help="Optional ticker whitelist file")
    parser.add_argument("--model", type=str, default=None, help="Override model architecture")
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "float32"],
        help="Storage dtype for embedding array (default float16)",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="array",
        choices=["array", "v2"],
        help="array = row-aligned (N,D) with processedX; v2 = [[name, vec], ...]",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default=None,
        help="Output .npy path (default: project/processedEmbedding.npy)",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")

    (
        project_folder_path,
        _,
        _,
        _,
        processed_x_file,
        _,
    ) = AppFolderPath.getMLChartProjectFolderPath(args.project)
    project_dir = Path(project_folder_path)

    try:
        x_raw = load_processed_x(
            project_dir=project_dir,
            x_file=Path(args.x_file) if args.x_file else None,
        )
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc

    x_path = Path(args.x_file) if args.x_file else Path(processed_x_file)

    if args.output_file:
        out_path = Path(args.output_file)
    else:
        out_path = project_dir / "processedEmbedding.npy"

    meta_out = out_path.with_suffix(".meta.json")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    dtype = np.float16 if args.dtype == "float16" else np.float32
    ticker_whitelist = load_ticker_whitelist(Path(args.ticker_file) if args.ticker_file else None)

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"processedX source: {args.x_file or project_dir}  rows={len(x_raw):,}")
    print(f"Format: {args.format}  dtype: {dtype}")

    export_embeddings(
        x_path=x_path,
        checkpoint_path=checkpoint_path,
        out_path=out_path,
        batch_size=args.batch_size,
        device=device,
        model_type=args.model,
        max_samples=args.max_samples,
        ticker_whitelist=ticker_whitelist,
        dtype=dtype,
        save_v2=args.format == "v2",
        meta_out=meta_out,
        x_raw=x_raw,
    )


if __name__ == "__main__":
    main()
