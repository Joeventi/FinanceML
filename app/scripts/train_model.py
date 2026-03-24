#!/usr/bin/env python3
"""
Standalone model training script extracted from `jupyter/training_walkthrough.ipynb`.

This script trains a neural network model on processed chart data.
It supports resuming training from a checkpoint.

Important: Checkpoints do NOT store the training data itself. When resuming,
the script will reload data from the processed files (processedX.npy, processedChange.npy).
The script will verify data consistency by comparing metadata (ticker counts, sample counts)
to ensure you're using the same dataset as the original training.

Example usage:

    # Train a new model
    python app/scripts/train_model.py \
        --project basic5D-5 \
        --batch-size 24 \
        --learning-rate 0.0001 \
        --epochs 1000

    # Resume training from a checkpoint (creates new file with "-resumed" suffix)
    python app/scripts/train_model.py \
        --project basic5D-5 \
        --batch-size 24 \
        --learning-rate 0.0001 \
        --epochs 1000 \
        --resume path/to/checkpoint.pt

    # Resume training and overwrite the original checkpoint
    python app/scripts/train_model.py \
        --project basic5D-5 \
        --batch-size 24 \
        --learning-rate 0.0001 \
        --epochs 1000 \
        --resume path/to/checkpoint.pt \
        --overwrite-checkpoint

    # Train with purchase delay (uses processedChange-delayN.npy)
    python app/scripts/train_model.py \
        --project basic5D-5 \
        --batch-size 24 \
        --learning-rate 0.0001 \
        --epochs 1000 \
        --purchase-delay 1

    # Train with a limit on the number of charts (useful for faster testing)
    python app/scripts/train_model.py \
        --project basic5D-5 \
        --batch-size 24 \
        --learning-rate 0.0001 \
        --epochs 1000 \
        --max-samples 10000
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, Subset

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

SCRIPT_PATH = Path(__file__).resolve()
APP_DIR = SCRIPT_PATH.parents[1]  # .../app
REPO_ROOT = APP_DIR.parent

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from commonPyLib.helpers.file import AppFolderPath  # noqa: E402
from commonPyLib.mlChart.models import Model, Model20d  # noqa: E402

# ---------------------------------------------------------------------------
# Dataset and Training Functions
# ---------------------------------------------------------------------------


class CustomDataset(Dataset):
    """Custom PyTorch Dataset for chart images and labels"""

    def __init__(self, x_array: np.ndarray, y_array: np.ndarray):
        self.x = x_array
        self.y = y_array
        assert self.x.shape[0] == self.y.shape[0], "X and Y must have the same number of samples"
        assert not np.isnan(self.x).any(), "X contains NaN values"
        assert not np.isnan(self.y).any(), "Y contains NaN values"
        logging.info(f"✅ Dataset created with {len(self)} samples")

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return torch.tensor(self.x[idx], dtype=torch.float32), torch.tensor(
            self.y[idx], dtype=torch.float32
        )


class ConfidenceEarlyStopping:
    """Early stopping with confidence monitoring"""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4, min_confidence: float = 0.55):
        self.patience = patience
        self.min_delta = min_delta
        self.min_confidence = min_confidence
        self.counter = 0
        self.best_loss = float("inf")
        self.best_confidence = 0.0

    def __call__(self, val_loss: float, val_confidence: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_confidence = val_confidence
            self.counter = 0
            return False
        elif val_confidence < self.min_confidence:
            self.counter += 1
            if self.counter >= self.patience:
                return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


def _find_processed_x_files(base_path: str | Path) -> list[str]:
    """
    Find all processedX files (single file or multiple files).
    Returns list of file paths, sorted by file number if multiple files.
    """
    base_path = Path(base_path)
    base_dir = base_path.parent
    base_name = base_path.name
    
    # Check for multi-file pattern: processedXfile*.npy
    # Try to find processedXfile*.npy files first
    pattern = str(base_dir / "processedXfile*.npy")
    matching_files = glob.glob(pattern)
    
    # Also check for test files
    pattern_test = str(base_dir / "processedXfile*-test.npy")
    matching_files.extend(glob.glob(pattern_test))
    
    if matching_files:
        # Sort by file number
        def extract_file_num(filepath: str) -> int:
            filename = Path(filepath).name
            try:
                # Extract number from processedXfile{N}.npy or processedXfile{N}-test.npy
                if "-test.npy" in filename:
                    num_str = filename.replace("processedXfile", "").replace("-test.npy", "")
                else:
                    num_str = filename.replace("processedXfile", "").replace(".npy", "")
                return int(num_str)
            except (ValueError, AttributeError):
                return 0
        
        matching_files.sort(key=extract_file_num)
        return matching_files
    
    # Fall back to single file
    if base_path.exists():
        return [str(base_path)]
    
    return []


def _load_multiple_processed_x_files(file_paths: list[str], logger: logging.Logger) -> np.ndarray:
    """Load and combine multiple processedXfile*.npy files."""
    all_data = []
    
    for file_path in file_paths:
        logger.info(f"   Loading {Path(file_path).name}...")
        try:
            file_data = np.load(file_path, allow_pickle=True)
            if len(file_data) > 0:
                all_data.extend(file_data)
                logger.info(f"      Loaded {len(file_data):,} charts from {Path(file_path).name}")
        except Exception as e:
            logger.warning(f"      Failed to load {file_path}: {e}")
    
    if not all_data:
        raise ValueError(f"No data loaded from {len(file_paths)} file(s)")
    
    return np.array(all_data, dtype=object)


def load_v2_xy(
    x_path: str,
    change_path: str,
    future_days: int,
    is_20d_model: bool = False,
    max_samples: int | None = None,
    min_confidence_threshold: float | None = None,
    allowed_tickers: set[str] | None = None,
    logger: logging.Logger | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load X (chart images) and Y (labels) from processed files with quality filtering."""
    if logger is None:
        logger = logging.getLogger("train_model")

    # Detect if using multi-file mode
    x_files = _find_processed_x_files(x_path)
    is_multi_file = len(x_files) > 1 or (len(x_files) == 1 and Path(x_files[0]).name.startswith("processedXfile"))
    
    logger.info(f"📊 Loading data from:")
    if is_multi_file:
        logger.info(f"   X files: {len(x_files)} processedXfile*.npy files")
        for f in x_files[:5]:  # Show first 5
            logger.info(f"      - {Path(f).name}")
        if len(x_files) > 5:
            logger.info(f"      ... and {len(x_files) - 5} more")
    else:
        logger.info(f"   X file: {x_path}")
    logger.info(f"   Change file: {change_path}")
    logger.info(f"   Future days: {future_days}")
    logger.info(f"   Model type: {'20D' if is_20d_model else '5D'}")
    logger.info(f"   Max samples: {max_samples}")
    logger.info(f"   Min confidence threshold: {min_confidence_threshold}")
    if allowed_tickers:
        logger.info(f"   Ticker whitelist enabled: {len(allowed_tickers)} tickers")

    # Load X: V2 format [[chart_name, matrix], ...]
    if is_multi_file:
        x_raw = _load_multiple_processed_x_files(x_files, logger)
    else:
        x_raw = np.load(x_path, allow_pickle=True)
    logger.info(f"   Raw X data shape: {x_raw.shape} (total charts: {len(x_raw):,})")

    matrices = []
    valid_indices = []
    skipped_missing_ticker = 0
    skipped_ticker_mismatch = 0

    for i, item in enumerate(x_raw):
        chart_name = None
        if isinstance(item, (list, np.ndarray)) and len(item) >= 1:
            if isinstance(item[0], str):
                chart_name = item[0].strip()

        if isinstance(item, (list, np.ndarray)) and len(item) >= 2:
            matrix = np.array(item[1], dtype=np.float32)
            # Remove extra dimension if present (1, 64, 60) -> (64, 60)
            if matrix.shape[0] == 1:
                matrix = matrix.squeeze(0)

            # Check for valid matrix (no NaN, reasonable values)
            if not np.isnan(matrix).any() and np.isfinite(matrix).all():
                ticker_ok = True
                if allowed_tickers:
                    if chart_name:
                        ticker = chart_name.split("_")[0].upper()
                        ticker_ok = ticker in allowed_tickers
                        if not ticker_ok:
                            skipped_ticker_mismatch += 1
                    else:
                        ticker_ok = False
                        skipped_missing_ticker += 1

                if ticker_ok:
                    matrices.append(matrix)
                    valid_indices.append(i)

        # Show progress for large datasets
        if (i + 1) % 10000 == 0:
            logger.info(f"   Processed {i + 1:,} matrices...")

    logger.info(f"   Valid matrices: {len(matrices):,} out of {len(x_raw):,}")
    if allowed_tickers:
        if skipped_ticker_mismatch > 0:
            logger.info(f"   Skipped {skipped_ticker_mismatch:,} samples not in ticker list")
        if skipped_missing_ticker > 0:
            logger.warning(f"   Skipped {skipped_missing_ticker:,} samples missing chart ticker info")

    # Load changes and pick specific future day (0-indexed)
    change_raw = np.load(change_path, allow_pickle=True)
    logger.info(f"   Raw change data shape: {change_raw.shape}")

    # Verify that change_raw has the same length as x_raw
    if len(change_raw) != len(x_raw):
        error_msg = (
            f"Mismatch between X and change data lengths: "
            f"X has {len(x_raw):,} entries, but change has {len(change_raw):,} entries. "
            f"This usually means the processed files are out of sync. "
            f"Please re-run process_charts_updated.py to regenerate the files."
        )
        logger.error(f"   ❌ {error_msg}")
        raise ValueError(error_msg)

    idx = max(0, int(future_days) - 1)
    labels_idx = []
    changes = []

    for i, arr in enumerate(change_raw):
        val = 0.0
        if isinstance(arr, (list, np.ndarray)) and len(arr) > idx:
            val = float(arr[idx])
        changes.append(val)
        labels_idx.append(1 if val >= 0.0 else 0)  # 1: Up, 0: Down

        if (i + 1) % 10000 == 0:
            logger.info(f"   Processed {i + 1:,} labels...")

    # Filter by valid indices
    valid_changes = [changes[i] for i in valid_indices]
    valid_labels = [labels_idx[i] for i in valid_indices]

    logger.info(f"   Valid labels: {len(valid_labels):,}")

    # Apply threshold filtering if specified
    if min_confidence_threshold is not None and min_confidence_threshold > 0:
        logger.info(f"   Applying threshold filter: |change| >= {min_confidence_threshold}%")
        threshold_indices = []
        threshold_filtered_changes = []
        threshold_filtered_labels = []

        for j, change_pct in enumerate(valid_changes):
            if abs(change_pct) >= min_confidence_threshold:
                threshold_indices.append(j)
                threshold_filtered_changes.append(change_pct)
                threshold_filtered_labels.append(valid_labels[j])

        logger.info(f"   After threshold filtering: {len(threshold_filtered_labels):,} samples")
        valid_labels = threshold_filtered_labels
        valid_changes = threshold_filtered_changes

        # Filter matrices to match threshold-filtered samples
        matrices = [matrices[j] for j in threshold_indices]
        logger.info(f"   Filtered matrices to match threshold: {len(matrices):,}")

    # Ensure homogeneous shape (stack matrices after filtering)
    try:
        x = np.stack(matrices, axis=0)
    except Exception:
        x = np.array(matrices, dtype=np.float32)

    logger.info(f"   X array shape: {x.shape}")

    # Handle different model input requirements
    if not is_20d_model:
        if len(x.shape) == 3:
            x = np.expand_dims(x, axis=1)
            logger.info(f"   Added channel dimension: {x.shape}")

    # Convert to one-hot: [1,0] = Up, [0,1] = Down
    labels_array = np.array(valid_labels, dtype=np.int64)
    y = np.eye(2, dtype=np.float32)[labels_array]
    y = y[:, [1, 0]]  # Swap columns so [1,0] = Up and [0,1] = Down

    logger.info(f"   Y array shape: {y.shape}")

    # Align lengths - they should match, but verify
    if len(x) != len(y):
        error_msg = (
            f"Mismatch after filtering: X has {len(x):,} samples, but Y has {len(y):,} samples. "
            f"This indicates a bug in the filtering logic."
        )
        logger.error(f"   ❌ {error_msg}")
        raise ValueError(error_msg)
    
    n = len(x)
    logger.info(f"   Final aligned length: {n:,} samples")

    # Apply max_samples limit if specified
    if max_samples and n > max_samples:
        logger.info(f"   Limiting to {max_samples:,} samples for better training")
        # Randomly sample to maintain class balance
        np.random.seed(42)  # For reproducibility
        indices = np.random.choice(n, max_samples, replace=False)
        x = x[indices]
        y = y[indices]
        n = max_samples
        logger.info(f"   Final dataset size: {n:,} samples")

    # Data quality analysis
    logger.info(f"📊 Data Quality Analysis:")
    logger.info(f"   X shape: {x.shape}")
    logger.info(f"   X dtype: {x.dtype}")
    logger.info(f"   X range: [{x.min():.3f}, {x.max():.3f}]")
    logger.info(f"   X mean: {x.mean():.3f}, std: {x.std():.3f}")
    logger.info(f"   Y shape: {y.shape}")

    # Class distribution
    class_counts = np.sum(y, axis=0)
    logger.info(f"   Class distribution:")
    logger.info(f"     Up: {class_counts[0]:,} ({class_counts[0]/n:.1%})")
    logger.info(f"     Down: {class_counts[1]:,} ({class_counts[1]/n:.1%})")

    # Check for class imbalance
    imbalance_ratio = max(class_counts) / min(class_counts) if min(class_counts) > 0 else float("inf")
    if imbalance_ratio > 2.0:
        logger.warning(f"   ⚠️  Class imbalance detected: ratio = {imbalance_ratio:.2f}")
    else:
        logger.info(f"   ✅ Classes are reasonably balanced")

    return x[:n], y[:n]


def train_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    use_amp,
    scaler,
    max_grad_norm=0.5,
):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    train_correct = 0
    train_total = 0
    train_class_correct = [0, 0]
    train_class_total = [0, 0]
    train_class_pred_total = [0, 0]
    train_confidences = []
    grad_norms = []

    for batch_idx, (x, y) in enumerate(train_loader):
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(x)
            loss = criterion(outputs, y.argmax(dim=1))

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            grad_norms.append(grad_norm.item())
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            grad_norms.append(grad_norm.item())
            optimizer.step()

        running_loss += loss.item()

        # Calculate confidence (max probability)
        probs = torch.softmax(outputs, dim=1)
        max_probs, predicted = torch.max(probs, 1)
        train_confidences.extend(max_probs.detach().cpu().numpy())

        y_indices = y.argmax(dim=1)
        train_total += y_indices.size(0)
        train_correct += (predicted == y_indices).sum().item()

        # Per-class stats
        for cls in range(2):
            cls_mask = y_indices == cls
            train_class_total[cls] += cls_mask.sum().item()
            train_class_correct[cls] += ((predicted == cls) & cls_mask).sum().item()
            train_class_pred_total[cls] += (predicted == cls).sum().item()

        if (batch_idx + 1) % 100 == 0:
            logging.info(f"   Batch {batch_idx + 1}/{len(train_loader)}: Loss={loss.item():.4f}")

    train_loss = running_loss / len(train_loader)
    train_accuracy = 100 * train_correct / train_total
    train_avg_confidence = np.mean(train_confidences) if train_confidences else 0.0
    avg_grad_norm = np.mean(grad_norms) if grad_norms else 0.0
    max_grad_norm_epoch = np.max(grad_norms) if grad_norms else 0.0

    return {
        "loss": train_loss,
        "accuracy": train_accuracy,
        "confidence": train_avg_confidence,
        "class_correct": train_class_correct,
        "class_total": train_class_total,
        "class_pred_total": train_class_pred_total,
        "avg_grad_norm": avg_grad_norm,
        "max_grad_norm": max_grad_norm_epoch,
    }


def validate_epoch(model, valid_loader, criterion, device):
    """Validate for one epoch"""
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    val_class_correct = [0, 0]
    val_class_total = [0, 0]
    val_class_pred_total = [0, 0]
    val_confidences = []

    with torch.no_grad():
        for x, y in valid_loader:
            x, y = x.to(device), y.to(device)

            outputs = model(x)
            loss = criterion(outputs, y.argmax(dim=1))
            val_loss += loss.item()

            probs = torch.softmax(outputs, dim=1)
            max_probs, predicted = torch.max(probs, 1)
            val_confidences.extend(max_probs.detach().cpu().numpy())

            y_indices = y.argmax(dim=1)
            val_total += y_indices.size(0)
            val_correct += (predicted == y_indices).sum().item()

            for cls in range(2):
                cls_mask = y_indices == cls
                val_class_total[cls] += cls_mask.sum().item()
                val_class_correct[cls] += ((predicted == cls) & cls_mask).sum().item()
                val_class_pred_total[cls] += (predicted == cls).sum().item()

    val_loss /= len(valid_loader)
    val_accuracy = 100 * val_correct / val_total
    val_avg_confidence = np.mean(val_confidences) if val_confidences else 0.0

    return {
        "loss": val_loss,
        "accuracy": val_accuracy,
        "confidence": val_avg_confidence,
        "class_correct": val_class_correct,
        "class_total": val_class_total,
        "class_pred_total": val_class_pred_total,
    }


def test_epoch(model, test_loader, criterion, device):
    """Test for one epoch"""
    model.eval()
    test_loss = 0.0
    test_correct = 0
    test_total = 0
    test_class_correct = [0, 0]
    test_class_total = [0, 0]
    test_class_pred_total = [0, 0]
    test_confidences = []

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)

            outputs = model(x)
            loss = criterion(outputs, y.argmax(dim=1))
            test_loss += loss.item()

            probs = torch.softmax(outputs, dim=1)
            max_probs, predicted = torch.max(probs, 1)
            test_confidences.extend(max_probs.detach().cpu().numpy())

            y_indices = y.argmax(dim=1)
            test_total += y_indices.size(0)
            test_correct += (predicted == y_indices).sum().item()

            for cls in range(2):
                cls_mask = y_indices == cls
                test_class_total[cls] += cls_mask.sum().item()
                test_class_correct[cls] += ((predicted == cls) & cls_mask).sum().item()
                test_class_pred_total[cls] += (predicted == cls).sum().item()

    test_loss /= len(test_loader)
    test_accuracy = 100 * test_correct / test_total
    test_avg_confidence = np.mean(test_confidences) if test_confidences else 0.0

    return {
        "loss": test_loss,
        "accuracy": test_accuracy,
        "confidence": test_avg_confidence,
        "class_correct": test_class_correct,
        "class_total": test_class_total,
        "class_pred_total": test_class_pred_total,
    }


def extract_training_metadata(
    processed_meta_path: str | Path,
    x_path: str | Path,
    change_path: str | Path,
    logger: logging.Logger | None = None,
    allowed_tickers: set[str] | None = None,
    filtered_sample_count: int | None = None,
) -> dict:
    """Extract ticker and date information from processed metadata and data files."""
    if logger is None:
        logger = logging.getLogger("train_model")

    meta_path = Path(processed_meta_path)
    if not meta_path.exists():
        logger.warning(f"Metadata file not found: {meta_path}")
        return {
            "error": "Metadata file not found",
            "tickers": [],
            "date_range": None,
            "total_samples": 0,
        }

    logger.info(f"📋 Extracting training metadata from {meta_path}")

    # Load metadata JSON
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta_data = json.load(f)
    except Exception as e:
        logger.error(f"Failed to load metadata: {e}")
        return {
            "error": f"Failed to load metadata: {e}",
            "tickers": [],
            "date_range": None,
            "total_samples": 0,
        }

    # Handle new format with tickerFileMap and charts array
    charts_array = None
    ticker_file_map = None
    
    if isinstance(meta_data, dict):
        # New format: {'tickerFileMap': {...}, 'charts': [...]}
        charts_array = meta_data.get("charts", [])
        ticker_file_map = meta_data.get("tickerFileMap", {})
        if ticker_file_map:
            logger.info(f"   Found tickerFileMap with {len(ticker_file_map)} tickers")
    elif isinstance(meta_data, list):
        # Old format: just an array
        charts_array = meta_data
    else:
        logger.warning(f"   Unexpected metadata format: {type(meta_data)}")
        charts_array = []

    # Parse chart names to extract tickers and dates
    tickers: set[str] = set()
    asof_dates: list[datetime] = []
    ticker_date_map: dict[str, list[str]] = defaultdict(list)

    for meta_entry in charts_array:
        if not isinstance(meta_entry, dict):
            continue

        chart_name = meta_entry.get("fileName", "")
        if not chart_name:
            continue

        # Parse chart name format: {ticker}_{initial_date}_{asof_date}_{prediction_date}
        parts = chart_name.split("_")
        if len(parts) >= 4:
            ticker = parts[0]
            if allowed_tickers and ticker.upper() not in allowed_tickers:
                continue
            asof_date_str = parts[2]  # asof_date is the key date for training

            tickers.add(ticker)
            ticker_date_map[ticker].append(asof_date_str)

            try:
                asof_date = pd.to_datetime(asof_date_str)
                asof_dates.append(asof_date)
            except Exception:
                continue

    # Calculate date range
    min_date = min(asof_dates) if asof_dates else None
    max_date = max(asof_dates) if asof_dates else None

    # Count samples per ticker
    ticker_counts = {ticker: len(dates) for ticker, dates in ticker_date_map.items()}

    # Get actual sample count from data files
    total_samples = 0
    try:
        if filtered_sample_count is not None:
            total_samples = filtered_sample_count
        else:
            # Check for multi-file mode
            x_files = _find_processed_x_files(x_path)
            if len(x_files) > 1 or (len(x_files) == 1 and Path(x_files[0]).name.startswith("processedXfile")):
                # Multi-file mode: count all files
                total_samples = 0
                for f in x_files:
                    try:
                        x_raw = np.load(f, allow_pickle=True)
                        total_samples += len(x_raw)
                    except Exception:
                        pass
            else:
                # Single file mode
                x_raw = np.load(x_path, allow_pickle=True)
                total_samples = len(x_raw)
    except Exception:
        pass

    metadata = {
        "total_samples": total_samples,
        "unique_tickers": sorted(list(tickers)),
        "ticker_count": len(tickers),
        "ticker_sample_counts": dict(sorted(ticker_counts.items())),
        "date_range": {
            "min": min_date.strftime("%Y-%m-%d") if min_date else None,
            "max": max_date.strftime("%Y-%m-%d") if max_date else None,
        },
        "total_unique_dates": len(set([d.strftime("%Y-%m-%d") for d in asof_dates])) if asof_dates else 0,
    }

    logger.info(f"   📊 Extracted metadata:")
    logger.info(f"      Total samples: {metadata['total_samples']:,}")
    logger.info(f"      Unique tickers: {metadata['ticker_count']}")
    logger.info(f"      Date range: {metadata['date_range']['min']} to {metadata['date_range']['max']}")
    logger.info(f"      Unique dates: {metadata['total_unique_dates']}")

    return metadata


def load_checkpoint_metadata(checkpoint_path: str | Path) -> dict | None:
    """Load training metadata from a checkpoint's metadata file if it exists."""
    checkpoint_file = Path(checkpoint_path)
    metadata_file = checkpoint_file.parent / f"{checkpoint_file.stem}_metadata.json"
    
    if not metadata_file.exists():
        return None
    
    try:
        with open(metadata_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        return metadata.get("data_metadata")
    except Exception:
        return None


def verify_data_consistency(
    current_metadata: dict,
    checkpoint_metadata: dict | None,
    logger: logging.Logger | None = None,
) -> bool:
    """
    Verify that current data matches the checkpoint's training data.
    
    Returns True if data appears consistent (or if verification isn't possible).
    Returns False if significant differences are detected.
    """
    if logger is None:
        logger = logging.getLogger("train_model")
    
    if checkpoint_metadata is None:
        logger.info(
            "ℹ️  No metadata file found for checkpoint - skipping data consistency check. "
            "This is OK if the checkpoint was created before metadata tracking was added."
        )
        logger.info("   Proceeding with resume. Ensure you're using the same dataset.")
        return True  # Assume OK if we can't verify - user should know what they're doing
    
    # Compare key metrics
    current_total = current_metadata.get("total_samples", 0)
    checkpoint_total = checkpoint_metadata.get("total_samples", 0)
    
    current_tickers = set(current_metadata.get("unique_tickers", []))
    checkpoint_tickers = set(checkpoint_metadata.get("unique_tickers", []))
    
    # Check sample count
    if current_total != checkpoint_total:
        logger.warning(
            f"⚠️  Data mismatch detected! "
            f"Current dataset has {current_total:,} samples, "
            f"but checkpoint was trained on {checkpoint_total:,} samples."
        )
        return False
    
    # Check ticker sets (allow for some differences, but warn if significant)
    ticker_diff = current_tickers.symmetric_difference(checkpoint_tickers)
    if ticker_diff:
        diff_ratio = len(ticker_diff) / max(len(current_tickers), len(checkpoint_tickers), 1)
        if diff_ratio > 0.01:  # More than 1% difference
            logger.warning(
                f"⚠️  Ticker mismatch detected! "
                f"{len(ticker_diff)} tickers differ between current data and checkpoint. "
                f"Current: {len(current_tickers)}, Checkpoint: {len(checkpoint_tickers)}"
            )
            logger.warning(
                f"   This may indicate different training data. "
                f"Resuming may produce inconsistent results."
            )
            return False
    
    logger.info("✅ Data consistency verified - using the same dataset as the checkpoint")
    return True


def load_ticker_list(file_path: str | Path, logger: logging.Logger | None = None) -> set[str]:
    """Load and normalize a ticker whitelist from a text file."""
    if logger is None:
        logger = logging.getLogger("train_model")

    path = Path(file_path)
    if not path.exists():
        logger.error(f"❌ Ticker list file not found: {path}")
        raise FileNotFoundError(f"Ticker list file not found: {path}")

    content = path.read_text(encoding="utf-8")
    # Allow comma-separated and multi-line formats
    tokens = content.replace(",", " ").split()
    tickers = {t.strip().upper() for t in tokens if t.strip()}

    if not tickers:
        logger.error(f"❌ No tickers found in list file: {path}")
        raise ValueError(f"No tickers found in ticker list file: {path}")

    logger.info(f"✅ Loaded {len(tickers)} tickers from {path.name}")
    logger.info(f"   Sample tickers: {', '.join(sorted(list(tickers))[:10])}")
    return tickers


def load_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: ReduceLROnPlateau,
    scaler: torch.cuda.amp.GradScaler | None,
    device: torch.device,
    logger: logging.Logger | None = None,
) -> dict:
    """
    Load a training checkpoint and restore model, optimizer, and scheduler state.
    
    Note: Checkpoints do NOT store the actual training data. When resuming,
    the data will be reloaded from the processed files. Use verify_data_consistency()
    to ensure the data matches what was used for the original training.
    """
    if logger is None:
        logger = logging.getLogger("train_model")

    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    logger.info(f"📂 Loading checkpoint from {checkpoint_file}")

    # Load checkpoint with weights_only=False to allow numpy objects in training history
    # This is safe since these are trusted checkpoint files created by our own training script
    checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=False)

    # Load model state
    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info("   ✅ Model state loaded")

    # Load optimizer state
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    logger.info("   ✅ Optimizer state loaded")

    # Load scheduler state if available
    if "scheduler_state_dict" in checkpoint:
        try:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            logger.info("   ✅ Scheduler state loaded")
        except Exception as e:
            logger.warning(f"   ⚠️  Could not load scheduler state: {e} (will continue with fresh scheduler)")

    # Load scaler state if available
    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        logger.info("   ✅ GradScaler state loaded")

    # Extract training history
    training_history = {
        "start_epoch": checkpoint.get("epoch", 0),
        "best_val_loss": checkpoint.get("best_val_loss", float("inf")),
        "train_losses": checkpoint.get("train_losses", []),
        "val_losses": checkpoint.get("val_losses", []),
        "train_accuracies": checkpoint.get("train_accuracies", []),
        "val_accuracies": checkpoint.get("val_accuracies", []),
        "learning_rates": checkpoint.get("learning_rates", []),
    }

    logger.info(f"   📊 Training history:")
    logger.info(f"      Starting epoch: {training_history['start_epoch']}")
    logger.info(f"      Best validation loss: {training_history['best_val_loss']:.4f}")
    logger.info(f"      Previous epochs completed: {len(training_history['train_losses'])}")

    return training_history


def save_training_metadata(
    training_metadata: dict,
    checkpoint_path: Path,
    training_config: dict,
    logger: logging.Logger | None = None,
) -> Path:
    """Save training metadata JSON file alongside model checkpoint."""
    if logger is None:
        logger = logging.getLogger("train_model")

    # Create metadata file path next to checkpoint
    metadata_path = checkpoint_path.parent / f"{checkpoint_path.stem}_metadata.json"

    # Combine all metadata
    full_metadata = {
        "training_timestamp": datetime.now().isoformat(),
        "training_config": training_config,
        "data_metadata": training_metadata,
    }

    try:
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(full_metadata, f, indent=2, ensure_ascii=False, default=str)

        logger.info(f"💾 Saved training metadata to {metadata_path}")
        return metadata_path
    except Exception as e:
        logger.error(f"Failed to save training metadata: {e}")
        raise


def _build_delay_change_path(base_path: Path, purchase_delay: int) -> Path:
    """Derive the processedChange-delayN filename from the base processedChange path."""
    base_name = base_path.name
    if base_name.startswith("processedChange"):
        suffix = base_name[len("processedChange") :]
    else:
        suffix = base_path.suffix
    delay_name = f"processedChange-delay{purchase_delay}{suffix}"
    return base_path.with_name(delay_name)


def _build_delay_meta_path(base_meta_path: Path, purchase_delay: int) -> Path:
    """Derive the processedMeta-delayN filename from the base processedMeta path."""
    base_name = base_meta_path.name
    if base_name.startswith("processedMeta"):
        suffix = base_name[len("processedMeta") :]
        # Handle both .json and -test.json
        if suffix.endswith(".json"):
            delay_name = f"processedMeta-delay{purchase_delay}{suffix}"
        else:
            delay_name = f"processedMeta-delay{purchase_delay}.json"
    else:
        delay_name = f"processedMeta-delay{purchase_delay}.json"
    return base_meta_path.with_name(delay_name)


def save_training_plots(
    train_losses: list[float],
    val_losses: list[float],
    train_accuracies: list[float],
    val_accuracies: list[float],
    learning_rates: list[float],
    output_path: str,
) -> None:
    """Save training plots to file"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Loss plot
    axes[0, 0].plot(train_losses, label="Train Loss", color="blue")
    axes[0, 0].plot(val_losses, label="Val Loss", color="red")
    axes[0, 0].set_title("Training and Validation Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Accuracy plot
    axes[0, 1].plot(train_accuracies, label="Train Accuracy", color="blue")
    axes[0, 1].plot(val_accuracies, label="Val Accuracy", color="red")
    axes[0, 1].set_title("Training and Validation Accuracy")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy (%)")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Learning rate plot
    axes[1, 0].plot(learning_rates, label="Learning Rate", color="green")
    axes[1, 0].set_title("Learning Rate Schedule")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Learning Rate")
    axes[1, 0].set_yscale("log")
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # Loss difference plot
    loss_diff = [val - train for train, val in zip(train_losses, val_losses)]
    axes[1, 1].plot(loss_diff, label="Val Loss - Train Loss", color="purple")
    axes[1, 1].set_title("Overfitting Indicator (Val - Train Loss)")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Loss Difference")
    axes[1, 1].axhline(y=0, color="black", linestyle="--", alpha=0.5)
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved training plots to {output_path}")


def train_model(
    project_name: str,
    future_days: int,
    is_20d_model: bool,
    batch_size: int,
    learning_rate: float,
    epochs: int,
    patience: int,
    min_delta: float,
    min_confidence_threshold: float | None,
    max_samples: int | None,
    num_workers: int,
    save_plots: bool,
    purchase_delay: int = 0,
    resume_checkpoint: str | None = None,
    overwrite_checkpoint: bool = False,
    ticker_list_file: str | None = None,
) -> None:
    """Main training function"""
    logger = logging.getLogger("train_model")

    # Get file paths
    (
        project_folder_path,
        _charts_folder_path,
        _project_models_folder_path,  # Not used - we use global models folder instead
        _raw_data_folder,
        processed_x_file,
        _processed_y_file,
    ) = AppFolderPath.getMLChartProjectFolderPath(project_name)

    # Use global models folder instead of project-specific one
    models_folder_path = AppFolderPath.mlChart.models

    # Validate purchase_delay
    if purchase_delay < 0:
        logger.warning("⚠️  purchase_delay cannot be negative. Defaulting to 0.")
        purchase_delay = 0

    # Build file paths - use delayed files if purchase_delay > 0
    base_change_path = Path(project_folder_path) / "processedChange.npy"
    base_meta_path = Path(project_folder_path) / "processedMeta.json"
    
    if purchase_delay > 0:
        change_path = str(_build_delay_change_path(base_change_path, purchase_delay))
        processed_meta_path = str(_build_delay_meta_path(base_meta_path, purchase_delay))
        
        # Verify delayed files exist
        if not Path(change_path).exists():
            logger.error(f"❌ Delayed change file not found: {change_path}")
            logger.error(f"   Please run process_charts_updated.py with --purchase-delay {purchase_delay} first.")
            raise FileNotFoundError(f"Delayed change file not found: {change_path}")
        
        if not Path(processed_meta_path).exists():
            logger.warning(f"⚠️  Delayed metadata file not found: {processed_meta_path}")
            logger.warning(f"   Will fall back to base metadata file for training metadata extraction.")
            processed_meta_path = str(base_meta_path)
    else:
        change_path = str(base_change_path)
        processed_meta_path = str(base_meta_path)

    logger.info(f"🚀 Starting training with configuration:")
    logger.info(f"   Project: {project_name}")
    logger.info(f"   Future days: {future_days}")
    logger.info(f"   Purchase delay: {purchase_delay} trading days")
    logger.info(f"   Model type: {'20D' if is_20d_model else '5D'}")
    logger.info(f"   Batch size: {batch_size}")
    logger.info(f"   Learning rate: {learning_rate}")
    logger.info(f"   Epochs: {epochs}")
    logger.info(f"   Models folder: {models_folder_path}")
    if ticker_list_file:
        logger.info(f"   Ticker filter file: {ticker_list_file}")
    if purchase_delay > 0:
        logger.info(f"   Using delayed change file: {change_path}")
        logger.info(f"   Using metadata file: {processed_meta_path}")

    # Load ticker whitelist if provided
    allowed_tickers: set[str] | None = None
    if ticker_list_file:
        allowed_tickers = load_ticker_list(ticker_list_file, logger)

    # Load data with quality filtering
    x_array, y_array = load_v2_xy(
        str(processed_x_file),
        change_path,
        future_days,
        is_20d_model,
        max_samples=max_samples,
        min_confidence_threshold=min_confidence_threshold,
        allowed_tickers=allowed_tickers,
        logger=logger,
    )

    if len(x_array) == 0 or len(y_array) == 0:
        logger.error("❌ No samples available after applying filters (ticker list / confidence / max_samples).")
        raise ValueError("No samples available after filtering.")

    # Extract training metadata (tickers, dates, etc.) after filters are applied
    training_metadata = extract_training_metadata(
        processed_meta_path,
        str(processed_x_file),
        change_path,
        logger,
        allowed_tickers=allowed_tickers,
        filtered_sample_count=len(x_array),
    )

    # Store training configuration
    training_config = {
        "project_name": project_name,
        "future_days": future_days,
        "purchase_delay": purchase_delay,
        "is_20d_model": is_20d_model,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "patience": patience,
        "min_delta": min_delta,
        "min_confidence_threshold": min_confidence_threshold,
        "max_samples": max_samples,
        "ticker_list_file": ticker_list_file,
    }

    # If resuming, verify data consistency
    checkpoint_data_metadata = None
    best_checkpoint_path: Path | None = None
    if resume_checkpoint:
        logger.info(f"♻️ Resuming training on existing model checkpoint: {resume_checkpoint}")
        logger.info("🔍 Continuing training from checkpoint...")
        logger.info("🔍 Verifying data consistency with checkpoint...")
        checkpoint_data_metadata = load_checkpoint_metadata(resume_checkpoint)
        is_consistent = verify_data_consistency(
            training_metadata, checkpoint_data_metadata, logger
        )
        if checkpoint_data_metadata is None:
            logger.info(
                "ℹ️ No existing metadata JSON found for this checkpoint. "
                "A new metadata file will be generated for the final model."
            )

        if not is_consistent:
            logger.warning(
                "⚠️  WARNING: Data inconsistency detected. "
                "Proceeding anyway, but results may be inconsistent."
            )
        else:
            # Same data verified, or metadata not available (old checkpoint)
            logger.info(
                "ℹ️  Retraining on the same data continues training for more epochs. "
                "This is fine if you want to train longer, but monitor for overfitting "
                "(validation loss increasing while training loss decreases)."
            )

    # Create dataset
    dataset = CustomDataset(x_array, y_array)
    total_size = len(dataset)

    # Calculate split sizes (60-20-20)
    train_size = int(0.6 * total_size)
    val_size = int(0.2 * total_size)
    test_size = total_size - train_size - val_size

    logger.info(f"📊 Dataset split:")
    logger.info(f"   Total samples: {total_size:,}")
    logger.info(f"   Train: {train_size:,} ({train_size/total_size:.1%})")
    logger.info(f"   Validation: {val_size:,} ({val_size/total_size:.1%})")
    logger.info(f"   Test: {test_size:,} ({test_size/total_size:.1%})")

    # Time-based split
    train_set = Subset(dataset, range(0, train_size))
    valid_set = Subset(dataset, range(train_size, train_size + val_size))
    test_set = Subset(dataset, range(train_size + val_size, total_size))

    # Create data loaders
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()

    # On Windows, multiprocessing with DataLoader can fail due to pickling issues
    # Especially with large datasets. Set num_workers=0 to use main process.
    effective_num_workers = num_workers
    if os.name == "nt" and num_workers > 0:
        logger.warning(
            f"⚠️  Windows detected: Setting num_workers from {num_workers} to 0 "
            f"to avoid multiprocessing pickling issues with large datasets."
        )
        effective_num_workers = 0

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, pin_memory=use_amp, num_workers=effective_num_workers
    )
    valid_loader = DataLoader(valid_set, batch_size=batch_size, shuffle=False, num_workers=effective_num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=effective_num_workers)

    logger.info(f"✅ Data loaders created:")
    logger.info(f"   Train batches: {len(train_loader)}")
    logger.info(f"   Val batches: {len(valid_loader)}")
    logger.info(f"   Test batches: {len(test_loader)}")

    # Calculate class weights
    class_counts = np.sum(y_array, axis=0)
    total_samples = len(y_array)

    logger.info(f"📊 Class distribution:")
    logger.info(f"   Up: {class_counts[0]:,} ({class_counts[0]/total_samples:.1%})")
    logger.info(f"   Down: {class_counts[1]:,} ({class_counts[1]/total_samples:.1%})")

    if class_counts[0] > 0 and class_counts[1] > 0:
        class_weights = total_samples / (2.0 * class_counts)
        logger.info(f"   Class weights: Up={class_weights[0]:.3f}, Down={class_weights[1]:.3f}")
    else:
        class_weights = np.ones(2)
        logger.info(f"   Using equal class weights")

    class_weights = torch.FloatTensor(class_weights).to(device)

    # Create model
    if is_20d_model:
        model = Model20d()
    else:
        model = Model()

    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info(f"🧠 Model created:")
    logger.info(f"   Type: {'Model20d' if is_20d_model else 'Model'}")
    logger.info(f"   Total parameters: {total_params:,}")
    logger.info(f"   Trainable parameters: {trainable_params:,}")

    # Use standard CrossEntropyLoss
    criterion = nn.CrossEntropyLoss(weight=class_weights).to(device)

    # Use standard Adam optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Learning rate scheduler
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, threshold=1e-4
    )

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # Load checkpoint if resuming
    start_epoch = 0
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    learning_rates = []
    best_val_loss = float("inf")
    patience_counter = 0

    if resume_checkpoint:
        logger.info(f"🔄 Resuming training from checkpoint...")
        training_history = load_checkpoint(
            resume_checkpoint, model, optimizer, scheduler, scaler, device, logger
        )
        start_epoch = training_history["start_epoch"]
        best_val_loss = training_history["best_val_loss"]
        train_losses = training_history["train_losses"]
        val_losses = training_history["val_losses"]
        train_accuracies = training_history["train_accuracies"]
        val_accuracies = training_history["val_accuracies"]
        learning_rates = training_history["learning_rates"]
        logger.info(f"   Resuming from epoch {start_epoch + 1} of {epochs}")

    # Initialize confidence early stopping
    confidence_early_stopping = ConfidenceEarlyStopping(
        patience=patience, min_delta=min_delta, min_confidence=0.55
    )

    logger.info(f"🔧 Training setup complete:")
    logger.info(f"   Device: {device}")
    logger.info(f"   Mixed precision: {use_amp}")
    logger.info(f"   Optimizer: Adam")
    logger.info(f"   Scheduler: ReduceLROnPlateau")
    if resume_checkpoint:
        logger.info(f"   Resuming: Yes (from epoch {start_epoch})")
    else:
        logger.info(f"   Resuming: No (starting fresh)")

    logger.info(f"\n{'='*60}")
    if resume_checkpoint:
        logger.info(f"TRAINING RESUMED (from epoch {start_epoch + 1})")
    else:
        logger.info(f"TRAINING STARTED")
    logger.info(f"{'='*60}")

    for epoch in range(start_epoch, epochs):
        logger.info(f"\nEpoch [{epoch + 1} / {epochs}]")

        # Training
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, use_amp, scaler)

        # Validation
        val_metrics = validate_epoch(model, valid_loader, criterion, device)

        # Test
        test_metrics = test_epoch(model, test_loader, criterion, device)

        # Update learning rate
        scheduler.step(val_metrics["loss"])
        current_lr = optimizer.param_groups[0]["lr"]

        # Store metrics
        train_losses.append(train_metrics["loss"])
        val_losses.append(val_metrics["loss"])
        train_accuracies.append(train_metrics["accuracy"])
        val_accuracies.append(val_metrics["accuracy"])
        learning_rates.append(current_lr)

        # Print epoch results
        logger.info(
            f"Train Loss: {train_metrics['loss']:.4f}, "
            f"Train Accuracy: {train_metrics['accuracy']:.2f}%, "
            f"Train Confidence: {train_metrics['confidence']:.3f}"
        )
        logger.info(
            f"Val Loss: {val_metrics['loss']:.4f}, "
            f"Val Accuracy: {val_metrics['accuracy']:.2f}%, "
            f"Val Confidence: {val_metrics['confidence']:.3f}"
        )
        logger.info(
            f"Test Loss: {test_metrics['loss']:.4f}, "
            f"Test Accuracy: {test_metrics['accuracy']:.2f}%, "
            f"Test Confidence: {test_metrics['confidence']:.3f}"
        )
        logger.info(f"Learning Rate: {current_lr:.6f}")
        logger.info(
            f"Gradient Norm: Avg={train_metrics['avg_grad_norm']:.3f}, "
            f"Max={train_metrics['max_grad_norm']:.3f}"
        )

        # Simplified accuracy logs
        train_up_acc = (
            train_metrics["class_correct"][0] / train_metrics["class_total"][0]
            if train_metrics["class_total"][0] > 0
            else 0
        )
        train_down_acc = (
            train_metrics["class_correct"][1] / train_metrics["class_total"][1]
            if train_metrics["class_total"][1] > 0
            else 0
        )
        val_up_acc = (
            val_metrics["class_correct"][0] / val_metrics["class_total"][0]
            if val_metrics["class_total"][0] > 0
            else 0
        )
        val_down_acc = (
            val_metrics["class_correct"][1] / val_metrics["class_total"][1]
            if val_metrics["class_total"][1] > 0
            else 0
        )
        test_up_acc = (
            test_metrics["class_correct"][0] / test_metrics["class_total"][0]
            if test_metrics["class_total"][0] > 0
            else 0
        )
        test_down_acc = (
            test_metrics["class_correct"][1] / test_metrics["class_total"][1]
            if test_metrics["class_total"][1] > 0
            else 0
        )

        logger.info(
            f"Train: Overall={train_metrics['accuracy']:.2f}%, "
            f"Up={train_up_acc:.2%}, Down={train_down_acc:.2%}"
        )
        logger.info(
            f"Val:   Overall={val_metrics['accuracy']:.2f}%, "
            f"Up={val_up_acc:.2%}, Down={val_down_acc:.2%}"
        )
        logger.info(
            f"Test:  Overall={test_metrics['accuracy']:.2f}%, "
            f"Up={test_up_acc:.2%}, Down={test_down_acc:.2%}"
        )

        # Check for extreme prediction bias
        up_predictions = train_metrics["class_pred_total"][0]
        down_predictions = train_metrics["class_pred_total"][1]
        total_predictions = up_predictions + down_predictions

        if total_predictions > 0:
            up_ratio = up_predictions / total_predictions
            down_ratio = down_predictions / total_predictions

            if up_ratio > 0.95 or down_ratio > 0.95:
                logger.warning(f"⚠️  WARNING: Extreme prediction bias detected!")
                logger.warning(f"   Up predictions: {up_predictions} ({up_ratio:.1%})")
                logger.warning(f"   Down predictions: {down_predictions} ({down_ratio:.1%})")

        # Early stopping with confidence monitoring
        should_stop = confidence_early_stopping(val_metrics["loss"], val_metrics["confidence"])

        if val_metrics["loss"] < (best_val_loss - min_delta):
            best_val_loss = val_metrics["loss"]
            patience_counter = 0
            logger.info(f"✅ New best validation loss: {best_val_loss:.4f}")

            # Save best model
            delay_suffix = f"-delay{purchase_delay}" if purchase_delay > 0 else ""
            
            if resume_checkpoint and not overwrite_checkpoint:
                # When resuming, create a new checkpoint with "-resumed" suffix (preserve original)
                model_name = f"Model-{project_name}{delay_suffix}-{datetime.now().strftime('%d_%b_%Y')}-resumed"
            elif resume_checkpoint and overwrite_checkpoint:
                # When resuming with overwrite flag, use the same name as original (updates it)
                original_checkpoint = Path(resume_checkpoint)
                # Extract base name from original (e.g., "Model-basic5D-5-21_Nov_2025_checkpoint" -> "Model-basic5D-5-21_Nov_2025")
                original_stem = original_checkpoint.stem.replace("_checkpoint", "")
                model_name = original_stem
            else:
                # New training
                model_name = f"Model-{project_name}{delay_suffix}-{datetime.now().strftime('%d_%b_%Y')}"
            
            # Use organized folder structure: 5 Days/ or 20 Days/
            models_folder = Path(models_folder_path) / ("20 Days" if is_20d_model else "5 Days")
            checkpoint_path = models_folder / f"{model_name}_checkpoint.pt"
            models_folder.mkdir(parents=True, exist_ok=True)

            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "train_losses": train_losses,
                "val_losses": val_losses,
                "train_accuracies": train_accuracies,
                "val_accuracies": val_accuracies,
                "learning_rates": learning_rates,
            }
            
            # Add scaler state if using mixed precision
            if use_amp and scaler is not None:
                checkpoint["scaler_state_dict"] = scaler.state_dict()

            # Check if overwriting existing checkpoint
            is_overwriting = checkpoint_path.exists()
            torch.save(checkpoint, checkpoint_path)
            
            if is_overwriting:
                logger.info(f"💾 Updated checkpoint at {checkpoint_path}")
            else:
                logger.info(f"💾 Saved checkpoint to {checkpoint_path}")

            best_checkpoint_path = checkpoint_path

            # Save training metadata alongside checkpoint
            try:
                save_training_metadata(training_metadata, checkpoint_path, training_config, logger)
            except Exception as e:
                logger.warning(f"Failed to save training metadata: {e}")
        else:
            patience_counter += 1
            logger.info(f"⏳ No improvement for {patience_counter} epochs")

            if patience_counter >= patience or should_stop:
                if should_stop:
                    logger.info(f"🛑 Confidence-based early stopping triggered!")
                    logger.info(f"   Final confidence: {val_metrics['confidence']:.3f}")
                else:
                    logger.info(f"🛑 Early stopping triggered after {epoch + 1} epochs!")
                break

    logger.info(f"\n{'='*60}")
    logger.info(f"TRAINING COMPLETED")
    logger.info(f"{'='*60}")

    # Ensure final model checkpoint always has accompanying metadata
    final_checkpoint_path: Path | None = best_checkpoint_path or (Path(resume_checkpoint) if resume_checkpoint else None)
    if final_checkpoint_path:
        metadata_file = final_checkpoint_path.parent / f"{final_checkpoint_path.stem}_metadata.json"
        if not metadata_file.exists():
            logger.info("🆕 Metadata file missing for final model checkpoint. Creating one now.")
            try:
                save_training_metadata(training_metadata, final_checkpoint_path, training_config, logger)
            except Exception as e:
                logger.warning(f"Failed to create metadata for final checkpoint: {e}")

    # Save training plots
    if save_plots:
        plots_path = Path(project_folder_path) / "training_plots.png"
        save_training_plots(
            train_losses, val_losses, train_accuracies, val_accuracies, learning_rates, str(plots_path)
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train neural network model on processed chart data.")
    parser.add_argument(
        "--project",
        default="basic5D-5",
        help="ML chart project name (default: basic5D-5).",
    )
    parser.add_argument(
        "--future-days",
        type=int,
        default=5,
        help="Number of future days to predict (default: 5).",
    )
    parser.add_argument(
        "--is-20d",
        action="store_true",
        help="Use 20-day model instead of 5-day model.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=24,
        help="Batch size for training (default: 24).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.0001,
        help="Initial learning rate (default: 0.0001).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1000,
        help="Maximum number of epochs (default: 1000).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Early stopping patience (default: 10).",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
        help="Minimum change to qualify as improvement (default: 1e-4).",
    )
    parser.add_argument(
        "--min-confidence-threshold",
        type=float,
        default=None,
        help="Minimum confidence threshold for filtering data (default: None).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to use (default: all).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of data loader workers (default: 4).",
    )
    parser.add_argument(
        "--save-plots",
        action="store_true",
        help="Save training plots to file.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint file to resume training from (optional).",
    )
    parser.add_argument(
        "--overwrite-checkpoint",
        action="store_true",
        help="When resuming, overwrite the original checkpoint instead of creating a new one with '-resumed' suffix.",
    )
    parser.add_argument(
        "--purchase-delay",
        type=int,
        default=0,
        help="Trading-day delay for using delayed change files (default: 0). "
             "If > 0, will use processedChange-delayN.npy and processedMeta-delayN.json "
             "instead of the regular files. The same processedX.npy will be used as input.",
    )
    parser.add_argument(
        "--ticker-list",
        type=str,
        default=None,
        help="Path to txt file containing tickers (comma or whitespace separated). "
             "If provided, training data will be filtered to these tickers.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console log level.",
    )

    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    train_model(
        project_name=args.project,
        future_days=args.future_days,
        is_20d_model=args.is_20d,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        patience=args.patience,
        min_delta=args.min_delta,
        min_confidence_threshold=args.min_confidence_threshold,
        max_samples=args.max_samples,
        num_workers=args.num_workers,
        save_plots=args.save_plots,
        purchase_delay=args.purchase_delay,
        resume_checkpoint=args.resume,
        overwrite_checkpoint=args.overwrite_checkpoint,
        ticker_list_file=args.ticker_list,
    )


if __name__ == "__main__":
    main()

