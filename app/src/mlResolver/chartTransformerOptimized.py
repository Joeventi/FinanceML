import numpy as np
import os
import json
import time
import psutil
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from typing import Dict, List, Tuple, Optional, Any
from PIL import Image
import multiprocessing as mp
from functools import partial
from pathlib import Path

# Import existing helpers
from .chartTransformerV2 import load_existing_processed_data, calculate_future_changes
from .processedShards import (
    DEFAULT_MAX_ENTRIES_PER_SHARD,
    append_to_shards,
    load_all_chart_names,
    total_processed_count,
)


def get_optimal_batch_size(total_charts: int, available_memory_gb: float) -> int:
    """Calculate optimal batch size based on available memory and chart count."""
    # Estimate memory per chart (roughly 32x15x4 bytes for 5-day, 64x60x4 for 20-day, etc.)
    estimated_memory_per_chart_mb = 0.5  # Conservative estimate
    
    # Use 70% of available memory for processing
    usable_memory_mb = available_memory_gb * 1024 * 0.7
    
    # Calculate batch size
    optimal_batch = int(usable_memory_mb / estimated_memory_per_chart_mb)
    
    # Clamp between reasonable bounds
    optimal_batch = max(100, min(optimal_batch, 5000))
    
    # For very large datasets, use larger batches
    if total_charts > 100000:
        optimal_batch = max(optimal_batch, 1000)
    
    return optimal_batch


def get_optimal_workers() -> int:
    """Calculate optimal number of workers based on CPU cores and memory."""
    cpu_count = mp.cpu_count()
    memory_gb = psutil.virtual_memory().total / (1024**3)
    
    # For I/O bound tasks, use more workers than CPU cores
    # But limit based on available memory
    if memory_gb >= 64:
        return min(cpu_count * 2, 32)  # Up to 32 workers for high-memory systems
    elif memory_gb >= 32:
        return min(cpu_count * 1.5, 16)  # Up to 16 workers for medium-memory systems
    else:
        return min(cpu_count, 8)  # Conservative for lower memory


def _target_wh(lookbackDays: int) -> Tuple[int, int]:
    """Return (width, height) for PIL resize."""
    if lookbackDays == 5:
        return (15, 32)
    if lookbackDays == 20:
        return (60, 64)
    if lookbackDays == 60:
        return (180, 96)
    return (60, 64)


def process_chart_optimized(args: Tuple) -> Tuple[str, Optional[np.ndarray], bool, Optional[str]]:
    """Optimized chart processing function for multiprocessing.

    args: (chart_name, chart_data, lookbackDays, chartsFolderPath, fileExtension[, chart_style])
    chart_style: "mplfinance" (default, LANCZOS resize) or "paper" (exact raster, no soft resize)
    """
    if len(args) >= 6:
        chart_name, chart_data, lookbackDays, chartsFolderPath, fileExtension, chart_style = args[:6]
    else:
        chart_name, chart_data, lookbackDays, chartsFolderPath, fileExtension = args[:5]
        chart_style = "mplfinance"

    try:
        fileNameWithExtension = f"{chart_name}{fileExtension}"
        fullPath = os.path.join(chartsFolderPath, fileNameWithExtension)

        if not os.path.exists(fullPath):
            return chart_name, None, False, f"File not found: {fullPath}"

        target_size = _target_wh(lookbackDays)  # (W, H)
        style = (chart_style or "mplfinance").strip().lower()

        with Image.open(fullPath) as image:
            if image.mode != "L":
                image = image.convert("L")

            if style == "paper":
                # Already painted at exact size — never LANCZOS (softens binary bars).
                if image.size != target_size:
                    image = image.resize(target_size, Image.Resampling.NEAREST)
                arr = np.array(image, dtype=np.float32)
                arr = (arr > 127.0).astype(np.float32) * 255.0
            else:
                # Existing mplfinance path: soft resize, then 5% threshold.
                image = image.resize(target_size, Image.Resampling.LANCZOS)
                arr = np.array(image, dtype=np.float32)
                arr = (arr > 12.75).astype(np.float32) * 255.0

            matrix = arr[None, ...]  # Shape: (1, H, W)
            return chart_name, matrix, True, None

    except Exception as e:
        return chart_name, None, False, str(e)


def preload_chart_paths(chartsFolderPath: str, fileExtension: str, chart_names: List[str]) -> Dict[str, str]:
    """Preload and validate chart file paths."""
    print("Preloading chart file paths...")
    valid_paths = {}
    missing_charts = []
    
    for chart_name in chart_names:
        full_path = os.path.join(chartsFolderPath, f"{chart_name}{fileExtension}")
        if os.path.exists(full_path):
            valid_paths[chart_name] = full_path
        else:
            missing_charts.append(chart_name)
    
    if missing_charts:
        print(f"Warning: {len(missing_charts)} chart files are missing")
        if len(missing_charts) <= 10:
            print("Missing charts:", missing_charts)
        else:
            print("First 10 missing:", missing_charts[:10])
    
    print(f"Valid chart paths: {len(valid_paths)}/{len(chart_names)}")
    return valid_paths


def chartDataTransformersOptimized(
    lookbackDays: int,
    futureDays: int,
    graphData: Dict[str, Any],
    chartsFolderPath: str,
    fileExtension: str = ".png",
    processedXFile: Optional[str] = None,
    processedChangeFile: Optional[str] = None,
    processedMetaFile: Optional[str] = None,
    processedDir: Optional[str] = None,
    maxWorkers: Optional[int] = None,
    threshold: float = 0,
    batchSize: Optional[int] = None,
    testMode: bool = False,
    progress_callback: Optional[callable] = None,
    flushEveryBatches: int = 1,
    use_multiprocessing: bool = True,
    maxEntriesPerShard: int = DEFAULT_MAX_ENTRIES_PER_SHARD,
    knownProcessedNames: Optional[set] = None,
    chartStyle: str = "mplfinance",
):
    """
    Optimized chart transformer.

    chartStyle:
      - "mplfinance": resize with LANCZOS then soft threshold (default)
      - "paper": exact paper raster load, nearest-only if size mismatch, hard binarize

    When processedDir is set (preferred), new rows are append-only into numbered
    shards under that directory. Existing shards are never rewritten in full.

    Legacy single-file paths (processedXFile/Change/Meta) remain supported.
    """
    chartStyle = (chartStyle or "mplfinance").strip().lower()
    print(f"Chart style: {chartStyle}")
    start_time = time.time()
    use_shards = bool(processedDir)
    print(f"[START] Starting optimized chart processing...")
    print(f"Total charts in graphData: {len(graphData)}")
    print(f"Charts folder: {chartsFolderPath}")
    print(f"Output mode: {'shards @ ' + str(processedDir) if use_shards else 'legacy single files'}")

    memory_gb = psutil.virtual_memory().total / (1024**3)
    cpu_count = mp.cpu_count()
    print(f"System: {cpu_count} CPU cores, {memory_gb:.1f}GB RAM")

    if batchSize is None:
        batchSize = get_optimal_batch_size(len(graphData), memory_gb)
        print(f"Auto-calculated batch size: {batchSize}")

    if maxWorkers is None:
        maxWorkers = get_optimal_workers()
        print(f"Auto-calculated workers: {maxWorkers}")

    print("Calculating future changes...")
    all_changes = calculate_future_changes(graphData, futureDays)

    if use_shards:
        if knownProcessedNames is not None:
            already = knownProcessedNames
        else:
            already = load_all_chart_names(processedDir)
        existing_count = total_processed_count(processedDir) if Path(processedDir).exists() else len(already)
        print(f"Charts already processed (shard names): {len(already):,}")
    else:
        existing_x, existing_change = load_existing_processed_data(
            processedXFile, processedChangeFile, testMode
        )
        already = set(existing_x.keys()) & set(existing_change.keys())
        existing_count = len(existing_x)
        print(f"Charts already processed (legacy): {existing_count:,}")

    charts_to_process = []
    for chart_name, chart_data in graphData.items():
        if chart_name in already:
            continue
        if threshold > 0:
            change_pct = abs(chart_data["change"] * 100)
            if change_pct < threshold:
                continue
        charts_to_process.append((chart_name, chart_data))

    print(f"Charts to process: {len(charts_to_process):,}")

    # Legacy mode still rebuilds the full list so old callers keep working.
    all_x_data: List[Any] = []
    all_change_data: List[Any] = []
    all_meta_data: List[Any] = []
    if not use_shards:
        charts_folder_path_obj = Path(chartsFolderPath)
        existing_chart_files = set()
        if charts_folder_path_obj.exists():
            for png_file in charts_folder_path_obj.glob(f"*{fileExtension}"):
                existing_chart_files.add(png_file.stem)
        for chart_name, matrix in existing_x.items():
            if chart_name in graphData or chart_name in existing_chart_files:
                all_x_data.append([chart_name, matrix])
                if chart_name in existing_change:
                    all_change_data.append(existing_change[chart_name])
                else:
                    all_change_data.append(all_changes.get(chart_name, [0.0] * futureDays))
                if chart_name in graphData:
                    cd = graphData[chart_name]
                    all_meta_data.append(
                        {
                            "fileName": chart_name,
                            "initialDate": cd.get("initialDate", "unknown"),
                            "asOfDate": cd.get("asOfDate", "unknown"),
                            "predictionDate": cd.get("predictionDate", "unknown"),
                            "asOfDateClose": cd.get("asOfDateClose", 0.0),
                            "predictionClose": cd.get("predictionClose", 0.0),
                            "change": cd.get("change", 0.0),
                            "source": "existing",
                        }
                    )
                else:
                    all_meta_data.append({"fileName": chart_name, "source": "existing"})

    if not charts_to_process:
        print("No new charts to process.")
        if not use_shards and all_x_data and processedXFile:
            # Preserve legacy rewrite of existing-only data
            np.save(processedXFile, np.array(all_x_data, dtype=object))
            if processedChangeFile:
                np.save(processedChangeFile, np.array(all_change_data))
            pmf = processedMetaFile
            if pmf is None and processedXFile:
                pmf = processedXFile.replace("processedX", "processedMeta").replace(".npy", ".json")
            if pmf:
                with open(pmf, "w", encoding="utf-8") as f:
                    json.dump(all_meta_data, f, ensure_ascii=False, indent=2)
        return {
            "processed_count": 0,
            "total_charts": len(graphData),
            "skipped_count": len(graphData),
            "failed_count": 0,
            "processing_time": time.time() - start_time,
            "charts_per_second": 0.0,
            "batch_size_used": batchSize,
            "workers_used": maxWorkers,
        }

    chart_names_to_process = [name for name, _ in charts_to_process]
    valid_paths = preload_chart_paths(chartsFolderPath, fileExtension, chart_names_to_process)
    charts_to_process = [(name, data) for name, data in charts_to_process if name in valid_paths]
    print(f"Charts with valid files: {len(charts_to_process):,}")

    total_batches = (len(charts_to_process) + batchSize - 1) // batchSize
    processed_count = 0
    failed_count = 0
    failure_reasons: Dict[str, int] = {}
    pending_x: List[Any] = []
    pending_change: List[Any] = []
    pending_meta: List[Any] = []

    print(f"Processing {len(charts_to_process)} charts in {total_batches} batches of {batchSize}")
    if progress_callback:
        progress_callback(
            {
                "phase": "processing",
                "current_batch": 0,
                "total_batches": total_batches,
                "processed_count": existing_count,
                "total_to_process": len(charts_to_process),
                "failed_count": 0,
            }
        )

    process_func = process_chart_optimized
    if use_multiprocessing and len(charts_to_process) > 1000:
        print("Using multiprocessing for better performance...")
    else:
        print("Using threading for smaller datasets...")

    def _flush_pending(label: str) -> None:
        nonlocal pending_x, pending_change, pending_meta
        if not pending_x:
            return
        if use_shards:
            result = append_to_shards(
                processedDir,
                pending_x,
                pending_change,
                pending_meta,
                max_entries_per_shard=maxEntriesPerShard,
            )
            print(
                f"Flushed {label}: appended {result['appended']} "
                f"into shards {result['shards_touched']} (total={result['total']:,})"
            )
        else:
            all_x_data.extend(pending_x)
            all_change_data.extend(pending_change)
            all_meta_data.extend(pending_meta)
            if processedXFile:
                np.save(processedXFile, np.array(all_x_data, dtype=object))
            if processedChangeFile:
                np.save(processedChangeFile, np.array(all_change_data))
            pmf = processedMetaFile
            if pmf is None and processedXFile:
                pmf = processedXFile.replace("processedX", "processedMeta").replace(".npy", ".json")
            if pmf:
                with open(pmf, "w", encoding="utf-8") as f:
                    json.dump(all_meta_data, f, ensure_ascii=False, indent=2)
            print(f"Flushed {label}: legacy total entries={len(all_x_data):,}")
        pending_x, pending_change, pending_meta = [], [], []

    for batch_idx in range(total_batches):
        batch_start_time = time.time()
        start_idx = batch_idx * batchSize
        end_idx = min(start_idx + batchSize, len(charts_to_process))
        batch_charts = charts_to_process[start_idx:end_idx]
        print(f"\nProcessing batch {batch_idx + 1}/{total_batches} ({len(batch_charts)} charts)")

        process_args = [
            (chart_name, chart_data, lookbackDays, chartsFolderPath, fileExtension, chartStyle)
            for chart_name, chart_data in batch_charts
        ]
        actual_workers = min(maxWorkers, len(batch_charts))

        if use_multiprocessing and len(batch_charts) > 100:
            with ProcessPoolExecutor(max_workers=actual_workers) as executor:
                results = list(executor.map(process_func, process_args))
        else:
            with ThreadPoolExecutor(max_workers=actual_workers) as executor:
                results = list(executor.map(process_func, process_args))

        batch_processed = 0
        batch_failed = 0
        for chart_name, matrix, success, error in results:
            if success and matrix is not None:
                pending_x.append([chart_name, matrix])
                pending_change.append(all_changes.get(chart_name, [0.0] * futureDays))
                pending_meta.append(
                    {
                        "fileName": chart_name,
                        "initialDate": graphData[chart_name].get("initialDate"),
                        "asOfDate": graphData[chart_name].get("asOfDate"),
                        "predictionDate": graphData[chart_name].get("predictionDate"),
                        "asOfDateClose": graphData[chart_name].get("asOfDateClose"),
                        "predictionClose": graphData[chart_name].get("predictionClose"),
                        "change": graphData[chart_name].get("change"),
                        "source": "new",
                    }
                )
                processed_count += 1
                batch_processed += 1
            else:
                failed_count += 1
                batch_failed += 1
                reason = error or "Unknown error"
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1

        batch_time = time.time() - batch_start_time
        charts_per_second = len(batch_charts) / batch_time if batch_time > 0 else 0
        print(
            f"Batch {batch_idx + 1} completed: {batch_processed} processed, "
            f"{batch_failed} failed"
        )
        print(f"Batch time: {batch_time:.2f}s, Speed: {charts_per_second:.1f} charts/sec")

        if progress_callback:
            progress_callback(
                {
                    "phase": "processing",
                    "current_batch": batch_idx + 1,
                    "total_batches": total_batches,
                    "processed_count": existing_count + processed_count,
                    "total_to_process": len(charts_to_process),
                    "failed_count": failed_count,
                    "charts_per_second": charts_per_second,
                }
            )

        if flushEveryBatches and ((batch_idx + 1) % flushEveryBatches == 0):
            try:
                _flush_pending(f"batch {batch_idx + 1}")
            except Exception as e:
                print(f"Warning: failed to flush batch {batch_idx + 1}: {e}")

    save_start = time.time()
    try:
        _flush_pending("final")
    except Exception as e:
        print(f"Warning: failed final flush: {e}")
        raise
    print(f"Save time: {time.time() - save_start:.2f}s")

    total_time = time.time() - start_time
    final_total = (
        total_processed_count(processedDir)
        if use_shards
        else (len(all_x_data) if all_x_data else existing_count + processed_count)
    )
    overall_speed = processed_count / total_time if total_time > 0 else 0

    print(f"[OK] Processing complete!")
    print(f"Total time: {total_time:.2f}s")
    print(f"Total entries on disk: {final_total:,}")
    print(f"New entries processed: {processed_count}")
    print(f"Failed: {failed_count}")
    print(f"Overall speed: {overall_speed:.1f} charts/sec")

    if failure_reasons:
        print("Failure reasons:")
        for reason, count in failure_reasons.items():
            print(f"  - {reason}: {count}")

    return {
        "processed_count": processed_count,
        "total_charts": len(graphData),
        "skipped_count": len(graphData) - processed_count,
        "failed_count": failed_count,
        "processing_time": total_time,
        "charts_per_second": overall_speed,
        "batch_size_used": batchSize,
        "workers_used": maxWorkers,
        "total_on_disk": final_total,
    }
