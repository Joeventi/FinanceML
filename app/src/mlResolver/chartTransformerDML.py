import os
import json
import gc
import time
from datetime import datetime
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
from PIL import Image
from torchvision import transforms
import torch
import torch.nn.functional as F

# DirectML for AMD/Intel/NVIDIA on Windows
try:
    import torch
    import torch_directml as dml
    TORCH_DML_AVAILABLE = True
except Exception:
    TORCH_DML_AVAILABLE = False

# Reuse helpers from V2 to keep format identical
from .chartTransformerV2 import load_existing_processed_data, calculate_future_changes


def check_dml_availability() -> Tuple[bool, str]:
    if not TORCH_DML_AVAILABLE:
        return False, "torch-directml not installed. pip install torch-directml"
    try:
        device = dml.device()
        return True, f"DirectML device ready: {device}"
    except Exception as e:
        return False, f"DirectML init failed: {e}"


def _target_hw(lookbackDays: int) -> Tuple[int, int]:
    if lookbackDays not in [5, 20, 60]:
        raise Exception(f"lookbackDays must be 5, 20, or 60, but got {lookbackDays}")
    if lookbackDays == 5:
        return (32, 15)
    if lookbackDays == 20:
        return (64, 60)
    return (96, 180)


def gpu_transform_image(pil_image: Image.Image, lookbackDays: int, device) -> torch.Tensor:
    """
    Perform grayscale, resize, threshold on GPU (DirectML) using torch ops.
    Returns tensor shaped (1, H, W) with values in [0, 255].
    """
    target_h, target_w = _target_hw(lookbackDays)

    # Convert PIL -> CPU float tensor [C,H,W] in [0,1]
    # Use torchvision.to_tensor equivalent
    img = np.array(pil_image)
    if img.ndim == 2:
        # Already grayscale HxW
        img = img[None, ...]  # 1,H,W
    else:
        # H,W,C -> C,H,W
        img = np.transpose(img, (2, 0, 1))
    t = torch.from_numpy(img).float() / 255.0  # C,H,W

    # If RGB, convert to grayscale on device
    t = t.to(device)
    if t.shape[0] == 3:
        # Standard luma transform
        r, g, b = t[0:1, ...], t[1:2, ...], t[2:3, ...]
        t = 0.299 * r + 0.587 * g + 0.114 * b  # 1,H,W
    elif t.shape[0] == 4:
        # RGBA -> RGB first
        r, g, b, _a = t[0:1, ...], t[1:2, ...], t[2:3, ...], t[3:4, ...]
        t = 0.299 * r + 0.587 * g + 0.114 * b
    else:
        # Assume single channel already
        if t.shape[0] != 1:
            t = t[:1, ...]

    # Add batch dimension for interpolate: [N,C,H,W]
    t = t.unsqueeze(0)  # 1,1,H,W
    # Resize to target using bilinear
    t = F.interpolate(t, size=(target_h, target_w), mode='bilinear', align_corners=False)
    # Remove batch
    t = t.squeeze(0)  # 1,H,W

    # Threshold and scale
    t = (t > 0.05).to(t.dtype) * 255.0
    return t


def process_chart_batch_dml(chart_batch: List[Tuple[str, Dict[str, Any]]],
                            lookbackDays: int,
                            chartsFolderPath: str,
                            fileExtension: str) -> List[Tuple[str, Optional[np.ndarray], bool, Optional[str]]]:
    """GPU-accelerated transforms on DirectML using torch ops."""
    results: List[Tuple[str, Optional[np.ndarray], bool, Optional[str]]] = []
    device = dml.device() if TORCH_DML_AVAILABLE else None

    for chart_name, _ in chart_batch:
        try:
            fileNameWithExtension = f"{chart_name}{fileExtension}"
            fullPath = os.path.join(chartsFolderPath, fileNameWithExtension)
            if not os.path.exists(fullPath):
                results.append((chart_name, None, False, f"File not found: {fullPath}"))
                continue

            with Image.open(fullPath) as image:
                # Perform transforms predominantly on GPU
                t = gpu_transform_image(image, lookbackDays, device) if TORCH_DML_AVAILABLE else None
                if t is None:
                    # Fallback to minimal CPU path
                    image = image.convert('L')
                    target_h, target_w = _target_hw(lookbackDays)
                    image = image.resize((target_w, target_h))
                    arr = np.array(image, dtype=np.float32)
                    arr = (arr > 0.05 * 255.0).astype(np.float32) * 255.0
                    matrix = arr[None, ...]  # 1,H,W
                else:
                    matrix = t.to('cpu').numpy()

                results.append((chart_name, matrix, True, None))
        except Exception as e:
            results.append((chart_name, None, False, str(e)))

    gc.collect()
    return results


def chartDataTransformersDML(
    lookbackDays: int,
    futureDays: int,
    graphData: Dict[str, Any],
    chartsFolderPath: str,
    fileExtension: str = ".png",
    processedXFile: Optional[str] = None,
    processedChangeFile: Optional[str] = None,
    processedMetaFile: Optional[str] = None,
    maxWorkers: int = 5000,
    threshold: float = 0,
    batchSize: int = 500,
    testMode: bool = False,
    progress_callback: Optional[callable] = None,
    flushEveryBatches: int = 1,
):
    """
    DirectML (AMD-friendly) chart transformer.
    Same output format as V2. Falls back gracefully if torch-directml is missing.
    Note: PIL/torchvision transforms remain CPU-bound; expect modest gains.
    """
    ok, info = check_dml_availability()
    if not ok:
        print(f"⚠️  DirectML unavailable: {info}")
        from .chartTransformerV2 import chartDataTransformersV2
        return chartDataTransformersV2(
            lookbackDays, futureDays, graphData, chartsFolderPath, fileExtension,
            processedXFile, processedChangeFile, processedMetaFile, maxWorkers,
            threshold, batchSize, testMode, progress_callback
        )

    print(f"🟢 DirectML enabled: {info}")
    print(f"Total charts to process: {len(graphData)}")
    print(f"Charts folder: {chartsFolderPath}")
    print(f"Batch size: {batchSize}")

    existing_x, existing_change = load_existing_processed_data(processedXFile, processedChangeFile, testMode)

    print("Calculating future changes...")
    all_changes = calculate_future_changes(graphData, futureDays)

    charts_to_process: List[Tuple[str, Dict[str, Any]]] = []
    for chart_name, chart_data in graphData.items():
        if chart_name in existing_x:
            continue
        if threshold > 0:
            future_changes = all_changes.get(chart_name, [])
            if future_changes and max(future_changes) < threshold:
                continue
        charts_to_process.append((chart_name, chart_data))

    print(f"Charts already processed: {len(existing_x)}")
    print(f"Charts to process: {len(charts_to_process)}")

    if not charts_to_process:
        return {
            'processed_count': len(existing_x),
            'total_charts': len(graphData),
            'skipped_count': len(graphData) - len(existing_x),
            'failed_count': 0
        }

    # Filter existing data to only include charts that are in the current graphData
    current_chart_names = set(graphData.keys())
    all_x_data = []
    all_change_data = []
    
    for chart_name, matrix in existing_x.items():
        if chart_name in current_chart_names:
            all_x_data.append([chart_name, matrix])
            if chart_name in existing_change:
                all_change_data.append(existing_change[chart_name])
            else:
                # Calculate missing change data
                if chart_name in all_changes:
                    all_change_data.append(all_changes[chart_name])
                else:
                    all_change_data.append([0.0] * futureDays)
        else:
            print(f"Removing obsolete chart from processed data: {chart_name}")

    processed_count = 0
    failed_count = 0
    total_batches = (len(charts_to_process) + batchSize - 1) // batchSize

    start_time = time.time()
    for batch_idx in range(total_batches):
        s = batch_idx * batchSize
        e = min((batch_idx + 1) * batchSize, len(charts_to_process))
        batch = charts_to_process[s:e]

        print(f"Processing DML batch {batch_idx + 1}/{total_batches} ({len(batch)} charts)")
        results = process_chart_batch_dml(batch, lookbackDays, chartsFolderPath, fileExtension)

        batch_processed = 0
        batch_failed = 0
        for chart_name, matrix, success, error in results:
            if success and matrix is not None:
                all_x_data.append([chart_name, matrix])
                all_change_data.append(all_changes.get(chart_name, [0.0] * futureDays))
                processed_count += 1
                batch_processed += 1
            else:
                batch_failed += 1
                failed_count += 1

        if progress_callback:
            progress_callback({
                'status': 'processing',
                'current_batch': batch_idx + 1,
                'total_batches': total_batches,
                'processed_count': len(existing_x) + processed_count,
                'total_to_process': len(charts_to_process),
                'failed_count': failed_count,
                'batch_processed': batch_processed,
                'batch_failed': batch_failed,
            })

        print(f"DML batch {batch_idx + 1} completed: {batch_processed} processed, {batch_failed} failed")

        # Flush partial results for crash resilience
        if flushEveryBatches and ((batch_idx + 1) % flushEveryBatches == 0):
            try:
                # Atomic save: write to temp files first, then rename
                if processedXFile:
                    temp_x_file = processedXFile + '.tmp'
                    np.save(temp_x_file, np.array(all_x_data, dtype=object))
                    os.replace(temp_x_file, processedXFile)
                    
                if processedChangeFile:
                    temp_change_file = processedChangeFile + '.tmp'
                    np.save(temp_change_file, np.array(all_change_data))
                    os.replace(temp_change_file, processedChangeFile)
                    
                pmf = processedMetaFile
                if pmf is None and processedXFile:
                    pmf = processedXFile.replace('processedX', 'processedMeta').replace('.npy', '.json')
                if pmf:
                    temp_meta_file = pmf + '.tmp'
                    with open(temp_meta_file, 'w') as f:
                        json.dump({
                            'created_at': datetime.now().isoformat(),
                            'lookback_days': lookbackDays,
                            'future_days': futureDays,
                            'total_charts': len(all_x_data),
                            'dml_processed': True,
                            'batch_size': batchSize,
                            'last_flush_batch': batch_idx + 1,
                        }, f, indent=2)
                    os.replace(temp_meta_file, pmf)
                    
                print(f"Flushed progress at batch {batch_idx + 1}")
                
                # Force garbage collection after each flush
                gc.collect()
                
            except Exception as e:
                print(f"Warning: failed to flush batch {batch_idx + 1}: {e}")
                # Clean up any temp files that might be left behind
                for temp_file in [processedXFile + '.tmp', processedChangeFile + '.tmp', pmf + '.tmp']:
                    if os.path.exists(temp_file):
                        try:
                            os.remove(temp_file)
                        except:
                            pass
        gc.collect()

    if all_x_data:
        if processedXFile:
            temp_x_file = processedXFile + '.tmp'
            np.save(temp_x_file, np.array(all_x_data, dtype=object))
            os.replace(temp_x_file, processedXFile)
            print(f"\nSaved {len(all_x_data)} X entries to {processedXFile}")
        if processedChangeFile:
            temp_change_file = processedChangeFile + '.tmp'
            np.save(temp_change_file, np.array(all_change_data))
            os.replace(temp_change_file, processedChangeFile)
            print(f"Saved {len(all_change_data)} change entries to {processedChangeFile}")
        if processedMetaFile is None and processedXFile:
            processedMetaFile = processedXFile.replace('processedX', 'processedMeta').replace('.npy', '.json')
        if processedMetaFile:
            temp_meta_file = processedMetaFile + '.tmp'
            meta = {
                'created_at': datetime.now().isoformat(),
                'lookback_days': lookbackDays,
                'future_days': futureDays,
                'total_charts': len(all_x_data),
                'dml_processed': True,
                'batch_size': batchSize,
            }
            with open(temp_meta_file, 'w') as f:
                json.dump(meta, f, indent=2)
            os.replace(temp_meta_file, processedMetaFile)
            print(f"Saved metadata to {processedMetaFile}")

    elapsed = time.time() - start_time
    print(f"\n✅ DirectML processing completed in {elapsed:.2f} seconds")
    print(f"Processed: {len(existing_x) + processed_count} charts")
    print(f"Failed: {failed_count} charts")

    return {
        'processed_count': len(existing_x) + processed_count,
        'total_charts': len(graphData),
        'skipped_count': len(graphData) - len(existing_x) - processed_count,
        'failed_count': failed_count,
        'dml_processed': True,
        'processing_time': elapsed,
    }


