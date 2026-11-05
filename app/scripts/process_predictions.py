#!/usr/bin/env python3
"""
Export model predictions for every processed chart, coupled with chart names.

Saves a single NPZ so identity cannot drift from the probability rows:

    names      (N,) object   chart name from processedX
    probs      (N, 2) float32  [P(Up), P(Down)]  — same class order as train_model / paper trader
    predicted  (N,) uint8      0=Up, 1=Down, 255=invalid/skipped
    confidence (N,) float32    max(P(Up), P(Down)); 0 if skipped

Usage:
    python app/scripts/process_predictions.py \
        --project basic5D-5 \
        --checkpoint "app/files/mlChart/models/5 Days/5D (28 Oct 2025).pt"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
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
from commonPyLib.mlChart.models import Model20d  # noqa: E402
from src.mlResolver.processedShards import load_processed_x  # noqa: E402
import process_embeddings as pe  # noqa: E402

CLASS_NAMES = ("Up", "Down")  # probs[:, 0] = Up, probs[:, 1] = Down
INVALID_CLASS = np.uint8(255)


def _name_from_item(item: Any, index: int) -> str:
    if isinstance(item, (list, np.ndarray)) and len(item) >= 1:
        return str(item[0])
    return f"index_{index}"


def export_predictions(
    x_path: Path,
    checkpoint_path: Path,
    out_path: Path,
    batch_size: int,
    device: torch.device,
    model_type: Optional[str],
    max_samples: Optional[int],
    meta_out: Optional[Path],
    x_raw: Optional[np.ndarray] = None,
) -> None:
    if x_raw is None:
        x_raw = np.load(x_path, allow_pickle=True)
    total = len(x_raw)
    if max_samples is not None:
        total = min(total, max_samples)

    model, config = pe.load_checkpoint_model(checkpoint_path, device, model_type)
    is_20d = bool(config.get("is_20d_model", isinstance(model, Model20d)))
    model.eval()

    names = np.empty(total, dtype=object)
    probs = np.zeros((total, 2), dtype=np.float32)
    predicted = np.full(total, INVALID_CLASS, dtype=np.uint8)
    confidence = np.zeros(total, dtype=np.float32)

    valid_count = 0
    skipped = 0
    start = time.time()

    batch_matrices: List[np.ndarray] = []
    batch_indices: List[int] = []

    def flush_batch() -> None:
        nonlocal valid_count
        if not batch_matrices:
            return
        x_batch = pe.prepare_batch_input(batch_matrices, is_20d).to(device)
        with torch.no_grad():
            logits = model(x_batch)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            batch_probs = F.softmax(logits, dim=1).cpu().numpy().astype(np.float32)
        pred = np.argmax(batch_probs, axis=1).astype(np.uint8)
        conf = np.max(batch_probs, axis=1)
        for j, idx in enumerate(batch_indices):
            probs[idx] = batch_probs[j]
            predicted[idx] = pred[j]
            confidence[idx] = conf[j]
        valid_count += len(batch_indices)
        batch_matrices.clear()
        batch_indices.clear()

    for i in range(total):
        item = x_raw[i]
        names[i] = _name_from_item(item, i)
        matrix = pe._matrix_from_item(item)
        if matrix is None:
            skipped += 1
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

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(
        tmp_path,
        names=names,
        probs=probs,
        predicted=predicted,
        confidence=confidence,
        class_names=np.array(CLASS_NAMES, dtype=object),
    )
    tmp_path.replace(out_path)

    elapsed = time.time() - start
    up_count = int(np.sum(predicted == 0))
    down_count = int(np.sum(predicted == 1))
    meta = {
        "checkpoint": str(checkpoint_path),
        "processedX": str(x_path),
        "output": str(out_path),
        "total_rows": total,
        "valid_predictions": valid_count,
        "skipped": skipped,
        "class_order": list(CLASS_NAMES),
        "pred_up": up_count,
        "pred_down": down_count,
        "format": "npz_coupled_names",
        "fields": {
            "names": "chart name from processedX, same row index",
            "probs": "[P(Up), P(Down)]",
            "predicted": "0=Up, 1=Down, 255=invalid",
            "confidence": "max class probability",
        },
        "model_config": config,
        "elapsed_sec": round(elapsed, 2),
    }
    if meta_out:
        meta_out.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_out, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)

    print()
    print(f"Rows: {total:,}")
    print(f"Valid predictions: {valid_count:,}")
    print(f"Skipped: {skipped:,}")
    print(f"Predicted Up: {up_count:,}  Down: {down_count:,}")
    print(f"Output: {out_path}")
    if meta_out:
        print(f"Meta: {meta_out}")
    print(f"Elapsed: {elapsed:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export coupled name+prediction NPZ from a model checkpoint."
    )
    parser.add_argument("--project", type=str, default="basic5D-5")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--x-file", type=str, default=None, help="Override processedX path")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit rows for smoke tests")
    parser.add_argument("--model", type=str, default=None, help="Override model architecture")
    parser.add_argument(
        "--output-file",
        type=str,
        default=None,
        help="Output .npz path (default: project/processedPredictions.npz)",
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
        out_path = project_dir / "processedPredictions.npz"
    if out_path.suffix != ".npz":
        out_path = out_path.with_suffix(".npz")

    meta_out = out_path.with_suffix(".meta.json")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"processedX source: {args.x_file or project_dir}  rows={len(x_raw):,}")
    print("Output format: NPZ with names + probs + predicted + confidence")

    export_predictions(
        x_path=x_path,
        checkpoint_path=checkpoint_path,
        out_path=out_path,
        batch_size=args.batch_size,
        device=device,
        model_type=args.model,
        max_samples=args.max_samples,
        meta_out=meta_out,
        x_raw=x_raw,
    )


if __name__ == "__main__":
    main()
