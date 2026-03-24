import numpy as np
import os
import json
import time
import psutil
import glob
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from typing import Dict, List, Tuple, Optional, Any
from PIL import Image
import multiprocessing as mp
from functools import partial
from pathlib import Path

# Import existing helpers
from .chartTransformerV2 import load_existing_processed_data, calculate_future_changes


def _get_processed_x_file_pattern(base_file: str) -> str:
    """Get the pattern for processedXfile*.npy files."""
    if base_file is None:
        return None
    base_dir = os.path.dirname(base_file)
    base_name = os.path.basename(base_file)
    # Convert processedX.npy -> processedXfile*.npy
    if base_name.startswith("processedX"):
        if base_name.endswith("-test.npy"):
            pattern = os.path.join(base_dir, "processedXfile*-test.npy")
        else:
            pattern = os.path.join(base_dir, "processedXfile*.npy")
        return pattern
    return None


def _load_multiple_processed_x_files(base_file: str, test_mode: bool = False) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """
    Load all processedXfile*.npy files and return:
    - existing_x: dict mapping chart_name -> matrix
    - ticker_to_file_map: dict mapping ticker -> file_number
    """
    existing_x = {}
    ticker_to_file_map = {}
    
    pattern = _get_processed_x_file_pattern(base_file)
    if not pattern:
        # Fall back to single file loading
        existing_x_dict, _ = load_existing_processed_data(base_file, None, test_mode)
        return existing_x_dict, {}
    
    # Find all matching files
    matching_files = glob.glob(pattern)
    matching_files.sort()  # Sort to ensure consistent ordering
    
    if not matching_files:
        # No split files found, try loading single file
        if base_file and os.path.exists(base_file):
            existing_x_dict, _ = load_existing_processed_data(base_file, None, test_mode)
            return existing_x_dict, {}
        return {}, {}
    
    print(f"Loading {len(matching_files)} processedX files...")
    
    for file_path in matching_files:
        # Extract file number from filename (processedXfile1.npy -> 1)
        base_name = os.path.basename(file_path)
        try:
            # Extract number from processedXfile{N}.npy
            if "-test.npy" in base_name:
                file_num_str = base_name.replace("processedXfile", "").replace("-test.npy", "")
            else:
                file_num_str = base_name.replace("processedXfile", "").replace(".npy", "")
            file_num = int(file_num_str)
        except (ValueError, AttributeError):
            print(f"Warning: Could not extract file number from {file_path}, skipping")
            continue
        
        try:
            x_data = np.load(file_path, allow_pickle=True)
            if len(x_data) > 0 and isinstance(x_data[0], (list, np.ndarray)) and len(x_data[0]) == 2:
                # V2 format
                for item in x_data:
                    if len(item) >= 2:
                        chart_name = item[0]
                        matrix = item[1]
                        existing_x[chart_name] = matrix
                        
                        # Extract ticker and map to file number
                        ticker = chart_name.split("_")[0].upper()
                        if ticker not in ticker_to_file_map:
                            ticker_to_file_map[ticker] = file_num
                
                print(f"  Loaded {len([i for i in x_data if len(i) >= 2])} charts from {base_name} (file {file_num})")
            else:
                print(f"Warning: Skipping old format file {file_path}")
        except Exception as e:
            print(f"Warning: Could not load {file_path}: {e}")
    
    print(f"Total loaded: {len(existing_x)} charts from {len(ticker_to_file_map)} tickers")
    return existing_x, ticker_to_file_map


def _load_ticker_file_map_from_meta(meta_file: str) -> Dict[str, int]:
    """Load tickerFileMap from processedMeta.json if it exists."""
    if not meta_file or not os.path.exists(meta_file):
        return {}
    
    try:
        with open(meta_file, 'r', encoding='utf-8') as f:
            meta_data = json.load(f)
        
        # Check if it's the new format with tickerFileMap
        if isinstance(meta_data, dict) and 'tickerFileMap' in meta_data:
            return meta_data['tickerFileMap']
        
        # Old format - return empty dict (will be built from files)
        return {}
    except Exception as e:
        print(f"Warning: Could not load tickerFileMap from {meta_file}: {e}")
        return {}


def _load_meta_charts_array(meta_file: str) -> List[Dict[str, Any]]:
    """Load charts array from processedMeta.json."""
    if not meta_file or not os.path.exists(meta_file):
        return []
    
    try:
        with open(meta_file, 'r', encoding='utf-8') as f:
            meta_data = json.load(f)
        
        # Check if it's the new format with charts array
        if isinstance(meta_data, dict) and 'charts' in meta_data:
            return meta_data['charts']
        
        # Old format - assume it's just the array
        if isinstance(meta_data, list):
            return meta_data
        
        return []
    except Exception as e:
        print(f"Warning: Could not load charts from {meta_file}: {e}")
        return []


def _save_meta_with_ticker_map(meta_file: str, charts: List[Dict[str, Any]], ticker_file_map: Dict[str, int]) -> None:
    """Save processedMeta.json with tickerFileMap and charts array."""
    meta_structure = {
        'tickerFileMap': ticker_file_map,
        'charts': charts
    }
    _atomic_save_json(meta_file, meta_structure)


def _assign_ticker_to_file(
    ticker: str,
    ticker_to_file_map: Dict[str, int],
    file_to_tickers: Dict[int, set],
    tickers_per_file: int,
) -> int:
    """
    Assign a ticker to a file number.
    Returns the file number the ticker should be assigned to.
    """
    ticker_upper = ticker.upper()
    
    # If ticker already assigned, return that file
    if ticker_upper in ticker_to_file_map:
        return ticker_to_file_map[ticker_upper]
    
    # Find a file with space (< tickers_per_file tickers)
    for file_num in sorted(file_to_tickers.keys()):
        if len(file_to_tickers[file_num]) < tickers_per_file:
            file_to_tickers[file_num].add(ticker_upper)
            ticker_to_file_map[ticker_upper] = file_num
            return file_num
    
    # No file has space, create new file
    new_file_num = max(file_to_tickers.keys()) + 1 if file_to_tickers else 1
    file_to_tickers[new_file_num] = {ticker_upper}
    ticker_to_file_map[ticker_upper] = new_file_num
    return new_file_num


def _get_processed_x_file_path(base_file: str, file_num: int, test_mode: bool = False) -> str:
    """Get the path for a specific processedXfile{N}.npy file."""
    if base_file is None:
        return None
    
    base_dir = os.path.dirname(base_file)
    base_name = os.path.basename(base_file)
    
    if base_name.startswith("processedX"):
        if test_mode or "-test.npy" in base_name:
            return os.path.join(base_dir, f"processedXfile{file_num}-test.npy")
        else:
            return os.path.join(base_dir, f"processedXfile{file_num}.npy")
    
    return base_file


class TimeoutRestartException(Exception):
    """Exception raised when a save operation exceeds the timeout and requires a restart."""
    pass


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


def process_chart_optimized(args: Tuple[str, Dict[str, Any], int, str, str]) -> Tuple[str, Optional[np.ndarray], bool, Optional[str]]:
    """Optimized chart processing function for multiprocessing."""
    chart_name, chart_data, lookbackDays, chartsFolderPath, fileExtension = args
    
    try:
        # Use PIL directly for better performance
        fileNameWithExtension = f"{chart_name}{fileExtension}"
        fullPath = os.path.join(chartsFolderPath, fileNameWithExtension)
        
        if not os.path.exists(fullPath):
            return chart_name, None, False, f"File not found: {fullPath}"
        
        # Load and process image in one go
        with Image.open(fullPath) as image:
            # Convert to grayscale immediately
            if image.mode != 'L':
                image = image.convert('L')
            
            # Resize based on lookback days
            if lookbackDays == 5:
                target_size = (15, 32)
            elif lookbackDays == 20:
                target_size = (60, 64)
            elif lookbackDays == 60:
                target_size = (180, 96)
            else:
                target_size = (60, 64)  # Default
            
            # Resize with high quality
            image = image.resize(target_size, Image.Resampling.LANCZOS)
            
            # Convert to numpy array and apply threshold
            arr = np.array(image, dtype=np.float32)
            arr = (arr > 12.75).astype(np.float32) * 255.0  # Threshold at 5% of 255
            
            # Add channel dimension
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


def _cleanup_temp_files(base_file: Optional[str]) -> None:
    """Remove orphaned temp files from previous runs."""
    if not base_file:
        return
    
    # Handle both old .tmp pattern and new tmp.ext pattern
    dir_path = os.path.dirname(base_file) if os.path.dirname(base_file) else "."
    base_name = os.path.basename(base_file)
    
    # Old pattern: processedX.npy.tmp
    old_temp = os.path.join(dir_path, f"{base_name}.tmp")
    if os.path.exists(old_temp):
        try:
            os.remove(old_temp)
        except Exception:
            pass
    
    # New pattern: processedXtmp.npy (for .npy files)
    if base_name.endswith('.npy'):
        new_temp = os.path.join(dir_path, base_name.replace('.npy', 'tmp.npy'))
        if os.path.exists(new_temp):
            try:
                os.remove(new_temp)
            except Exception:
                pass
    
    # New pattern: processedMetatmp.json (for .json files)
    if base_name.endswith('.json'):
        new_temp = os.path.join(dir_path, base_name.replace('.json', 'tmp.json'))
        if os.path.exists(new_temp):
            try:
                os.remove(new_temp)
            except Exception:
                pass
    
    # Also clean up old .batch*.tmp patterns
    for path in glob.glob(os.path.join(dir_path, f"{base_name}.batch*.tmp")):
        try:
            os.remove(path)
        except Exception:
            pass


def _atomic_save_np(target_path: str, array: np.ndarray, dtype=object, timeout_seconds: int = 600) -> None:
    """Atomically save numpy array to target_path."""
    start_time = time.time()
    # Normalize path for Windows
    target_path = os.path.normpath(target_path)
    
    # Ensure directory exists
    dir_path = os.path.dirname(target_path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)
    
    # Remove .npy extension before adding tmp (np.save will add .npy back)
    if target_path.endswith('.npy'):
        base_path = target_path[:-4]  # Remove .npy
        temp_path = os.path.normpath(f"{base_path}tmp.npy")
    else:
        temp_path = os.path.normpath(f"{target_path}tmp.npy")
    
    # Check array size before saving (for debugging)
    try:
        array_size = len(array) if hasattr(array, '__len__') else 'unknown'
        print(f"DEBUG: Attempting to save array of size {array_size} to {temp_path}")
    except Exception:
        pass
    
    try:
        # Convert to numpy array first to catch conversion errors
        try:
            np_array = np.array(array, dtype=dtype)
        except Exception as conv_e:
            raise IOError(f"Failed to convert array to numpy array: {conv_e}") from conv_e
        
        # Save to temp file - np.save() should close the file handle automatically
        try:
            np.save(temp_path, np_array)
        except MemoryError as mem_e:
            raise IOError(f"Out of memory saving {temp_path} (array size: {len(array) if hasattr(array, '__len__') else 'unknown'}): {mem_e}") from mem_e
        except Exception as save_e:
            raise IOError(f"np.save() failed for {temp_path}: {save_e}") from save_e
    except IOError:
        raise  # Re-raise IOError as-is
    except Exception as e:
        raise IOError(f"Failed to save temp file {temp_path}: {e}") from e
    
    # Verify temp file was created and has content before replacing
    if not os.path.exists(temp_path):
        raise IOError(f"Temp file was not created: {temp_path}")
    
    # On Windows, ensure file is fully written by checking size
    max_wait = 5  # seconds
    wait_time = 0.1
    waited = 0
    while waited < max_wait:
        try:
            if os.path.getsize(temp_path) > 0:
                break
        except (OSError, IOError):
            # File might still be opening
            pass
        time.sleep(wait_time)
        waited += wait_time
    else:
        if not os.path.exists(temp_path) or os.path.getsize(temp_path) == 0:
            raise IOError(f"Temp file {temp_path} is empty or missing after save")
    
    try:
        os.replace(temp_path, target_path)
        # Explicitly verify and remove temp file after successful replace (Windows safety)
        # os.replace() should remove the source, but on Windows it may persist if file handles are open
        if os.path.exists(temp_path):
            try:
                # Small delay to allow file handles to close
                time.sleep(0.1)
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            except Exception:
                pass
    except Exception as e:
        # If replace fails, try to clean up temp file
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass
        raise IOError(f"Failed to replace temp file {temp_path} -> {target_path}: {e}") from e

    elapsed = time.time() - start_time
    if elapsed > timeout_seconds:
        print(f"ERROR: Atomic save exceeded {timeout_seconds}s for {target_path}, requesting restart.")
        raise TimeoutRestartException(f"Atomic save exceeded {timeout_seconds}s for {target_path}")


def _atomic_save_json(target_path: str, data: list, timeout_seconds: int = 600) -> None:
    """Atomically save JSON data to target_path."""
    start_time = time.time()
    # Normalize path for Windows
    target_path = os.path.normpath(target_path)
    
    # Ensure directory exists
    dir_path = os.path.dirname(target_path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)
    
    # Remove .json extension before adding tmp
    if target_path.endswith('.json'):
        base_path = target_path[:-5]  # Remove .json
        temp_path = os.path.normpath(f"{base_path}tmp.json")
    else:
        temp_path = os.path.normpath(f"{target_path}tmp.json")
    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()  # Ensure data is written
            os.fsync(f.fileno())  # Force write to disk (Unix/Windows)
    except Exception as e:
        raise IOError(f"Failed to save temp JSON file {temp_path}: {e}") from e
    
    # Verify temp file was created before replacing
    if not os.path.exists(temp_path):
        raise IOError(f"Temp JSON file was not created: {temp_path}")
    
    try:
        os.replace(temp_path, target_path)
        # Explicitly verify and remove temp file after successful replace (Windows safety)
        # os.replace() should remove the source, but on Windows it may persist if file handles are open
        if os.path.exists(temp_path):
            try:
                # Small delay to allow file handles to close
                time.sleep(0.1)
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            except Exception:
                pass
    except Exception as e:
        # If replace fails, try to clean up temp file
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass
        raise IOError(f"Failed to replace temp JSON file {temp_path} -> {target_path}: {e}") from e

    elapsed = time.time() - start_time
    if elapsed > timeout_seconds:
        print(f"ERROR: Atomic JSON save exceeded {timeout_seconds}s for {target_path}, requesting restart.")
        raise TimeoutRestartException(f"Atomic JSON save exceeded {timeout_seconds}s for {target_path}")


def _atomic_append_np(new_items: list, main_path: str, dtype=object) -> None:
    """Append new items to a numpy file atomically."""
    print(f"DEBUG: _atomic_append_np called with {len(new_items)} new items for {main_path}")
    existing = []
    if os.path.exists(main_path):
        try:
            print(f"DEBUG: Loading existing file {main_path}...")
            existing_data = np.load(main_path, allow_pickle=True)
            print(f"DEBUG: Loaded existing file, converting to list (size: {len(existing_data)})...")
            existing = existing_data.tolist()
            print(f"DEBUG: Converted to list, existing size: {len(existing)}")
            del existing_data  # Free memory
        except Exception as load_e:
            print(f"WARNING: Failed to load existing file {main_path}: {load_e}")
            existing = []
    
    print(f"DEBUG: Merging {len(existing)} existing + {len(new_items)} new items...")
    merged = existing + new_items
    print(f"DEBUG: Merged size: {len(merged)}, calling _atomic_save_np...")
    _atomic_save_np(main_path, merged, dtype=dtype)
    print(f"DEBUG: _atomic_append_np completed successfully")


def _atomic_append_json(new_items: list, main_path: str) -> None:
    """Append new items to a JSON file atomically."""
    existing = []
    if os.path.exists(main_path):
        try:
            with open(main_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
                if not isinstance(existing, list):
                    existing = []
        except Exception:
            existing = []
    merged = existing + new_items
    _atomic_save_json(main_path, merged)


def chartDataTransformersOptimized(
    lookbackDays: int,
    futureDays: int,
    graphData: Dict[str, Any],
    chartsFolderPath: str,
    fileExtension: str = ".png",
    processedXFile: Optional[str] = None,
    processedChangeFile: Optional[str] = None,
    processedMetaFile: Optional[str] = None,
    maxWorkers: Optional[int] = None,
    threshold: float = 0,
    batchSize: Optional[int] = None,
    testMode: bool = False,
    progress_callback: Optional[callable] = None,
    flushEveryBatches: int = 10,
    use_multiprocessing: bool = True,
    tickersPerFile: Optional[int] = None,
):
    """
    Optimized chart transformer with performance improvements:
    - Automatic batch size optimization
    - Optimal worker count calculation
    - Preloading and validation
    - Memory-efficient processing
    - Performance monitoring
    """
    
    start_time = time.time()
    print(f"🚀 Starting optimized chart processing...")
    print(f"Total charts to process: {len(graphData)}")
    print(f"Charts folder: {chartsFolderPath}")
    
    # Get system info
    memory_gb = psutil.virtual_memory().total / (1024**3)
    cpu_count = mp.cpu_count()
    print(f"System: {cpu_count} CPU cores, {memory_gb:.1f}GB RAM")
    
    # Optimize parameters
    if batchSize is None:
        batchSize = get_optimal_batch_size(len(graphData), memory_gb)
        print(f"Auto-calculated batch size: {batchSize}")
    
    if maxWorkers is None:
        maxWorkers = get_optimal_workers()
        print(f"Auto-calculated workers: {maxWorkers}")
    
    # Load existing processed data
    # If tickersPerFile is set, load from multiple files; otherwise use single file
    if tickersPerFile and tickersPerFile > 0:
        existing_x, ticker_to_file_map = _load_multiple_processed_x_files(processedXFile, testMode)
        # Also try to load tickerFileMap from metadata (more reliable)
        if processedMetaFile:
            meta_ticker_map = _load_ticker_file_map_from_meta(processedMetaFile)
            if meta_ticker_map:
                ticker_to_file_map = meta_ticker_map
                print(f"Loaded tickerFileMap from metadata: {len(ticker_to_file_map)} tickers")
        # Load change data (single file)
        _, existing_change = load_existing_processed_data(None, processedChangeFile, testMode)
    else:
        existing_x, existing_change = load_existing_processed_data(processedXFile, processedChangeFile, testMode)
        ticker_to_file_map = {}

    # Cleanup orphaned temp files from previous crashes
    if tickersPerFile and tickersPerFile > 0:
        # Clean up temp files for all processedXfile*.npy files
        if processedXFile:
            dir_path = os.path.dirname(processedXFile) if os.path.dirname(processedXFile) else "."
            for temp_file in glob.glob(os.path.join(dir_path, "processedXfile*tmp.npy")):
                try:
                    os.remove(temp_file)
                except Exception:
                    pass
            for temp_file in glob.glob(os.path.join(dir_path, "processedXfile*-test*tmp.npy")):
                try:
                    os.remove(temp_file)
                except Exception:
                    pass
    else:
        _cleanup_temp_files(processedXFile)
    _cleanup_temp_files(processedChangeFile)
    if processedMetaFile:
        _cleanup_temp_files(processedMetaFile)
    
    # Calculate future changes for all charts
    print("Calculating future changes...")
    all_changes = calculate_future_changes(graphData, futureDays)
    
    # Filter out charts that already exist and meet threshold
    charts_to_process = []
    current_chart_names = set(graphData.keys())
    
    # Build set of charts that have valid PNG files (for checking if existing charts should be kept)
    charts_folder_path_obj = Path(chartsFolderPath)
    existing_chart_files = set()
    if charts_folder_path_obj.exists():
        for png_file in charts_folder_path_obj.glob(f"*{fileExtension}"):
            existing_chart_files.add(png_file.stem)  # chart name without extension
    
    for chart_name, chart_data in graphData.items():
        # Skip if already processed
        if chart_name in existing_x and chart_name in existing_change:
            continue
            
        # Check threshold
        if threshold > 0:
            change_pct = abs(chart_data['change'] * 100)
            if change_pct < threshold:
                continue
        
        charts_to_process.append((chart_name, chart_data))
    
    print(f"Charts already processed: {len(existing_x)}")
    print(f"Charts to process: {len(charts_to_process)}")
    print(f"Charts with valid PNG files: {len(existing_chart_files)}")
    
    # Initialize data structures FIRST (before early return check)
    all_x_data = []
    all_change_data = []
    all_meta_data = []
    last_flush_index = 0
    
    # For multi-file mode: track which file each chart belongs to
    chart_to_file_map = {}  # chart_name -> file_number
    file_to_tickers = {}  # file_number -> set of tickers
    file_to_charts = {}  # file_number -> list of chart_names (in order)
    
    # Initialize file tracking if using multi-file mode
    if tickersPerFile and tickersPerFile > 0:
        # Build file_to_tickers from existing ticker_to_file_map
        for ticker, file_num in ticker_to_file_map.items():
            if file_num not in file_to_tickers:
                file_to_tickers[file_num] = set()
            file_to_tickers[file_num].add(ticker)
        
        # Load existing charts array to maintain order
        existing_meta_charts = _load_meta_charts_array(processedMetaFile)
        for meta_entry in existing_meta_charts:
            if isinstance(meta_entry, dict) and 'fileName' in meta_entry:
                chart_name = meta_entry['fileName']
                ticker = chart_name.split("_")[0].upper()
                if ticker in ticker_to_file_map:
                    file_num = ticker_to_file_map[ticker]
                    chart_to_file_map[chart_name] = file_num
                    if file_num not in file_to_charts:
                        file_to_charts[file_num] = []
                    file_to_charts[file_num].append(chart_name)
        
        print(f"Initialized file tracking: {len(file_to_tickers)} files, {sum(len(tickers) for tickers in file_to_tickers.values())} tickers")
    
    # Add existing data first, but keep charts that either:
    # 1. Are in current graphData (newly processed or need reprocessing), OR
    # 2. Have a valid PNG file (already processed but still valid)
    for chart_name, matrix in existing_x.items():
        # Keep chart if it's in graphData OR if the PNG file still exists
        if chart_name in current_chart_names or chart_name in existing_chart_files:
            # Track file assignment for multi-file mode
            if tickersPerFile and tickersPerFile > 0:
                ticker = chart_name.split("_")[0].upper()
                # Use existing assignment if available, otherwise assign
                if chart_name in chart_to_file_map:
                    file_num = chart_to_file_map[chart_name]
                elif ticker in ticker_to_file_map:
                    file_num = ticker_to_file_map[ticker]
                    chart_to_file_map[chart_name] = file_num
                else:
                    file_num = _assign_ticker_to_file(ticker, ticker_to_file_map, file_to_tickers, tickersPerFile)
                    chart_to_file_map[chart_name] = file_num
                
                if file_num not in file_to_charts:
                    file_to_charts[file_num] = []
                file_to_charts[file_num].append(chart_name)
            
            all_x_data.append([chart_name, matrix])
            if chart_name in existing_change:
                all_change_data.append(existing_change[chart_name])
            else:
                if chart_name in all_changes:
                    all_change_data.append(all_changes[chart_name])
                else:
                    all_change_data.append([0.0] * futureDays)
            
            # Build metadata entry, using graphData if available for full details
            if chart_name in graphData:
                chart_data = graphData[chart_name]
                all_meta_data.append({
                    'fileName': chart_name,
                    'initialDate': chart_data.get('initialDate', 'unknown'),
                    'asOfDate': chart_data.get('asOfDate', 'unknown'),
                    'predictionDate': chart_data.get('predictionDate', 'unknown'),
                    'asOfDateClose': chart_data.get('asOfDateClose', 0.0),
                    'predictionClose': chart_data.get('predictionClose', 0.0),
                    'change': chart_data.get('change', 0.0),
                    'source': 'existing'
                })
            else:
                # Minimal metadata if not in graphData
                all_meta_data.append({
                    'fileName': chart_name,
                    'source': 'existing'
                })
        else:
            # Only remove if PNG file doesn't exist (truly obsolete)
            if chart_name not in existing_chart_files:
                print(f"Removing obsolete chart from processed data (PNG file missing): {chart_name}")
            else:
                # Chart has PNG but not in graphData - likely already processed, keep it
                print(f"Keeping already-processed chart (not in graphData but PNG exists): {chart_name}")
                
                # Track file assignment for multi-file mode
                if tickersPerFile and tickersPerFile > 0:
                    ticker = chart_name.split("_")[0].upper()
                    if chart_name in chart_to_file_map:
                        file_num = chart_to_file_map[chart_name]
                    elif ticker in ticker_to_file_map:
                        file_num = ticker_to_file_map[ticker]
                        chart_to_file_map[chart_name] = file_num
                    else:
                        file_num = _assign_ticker_to_file(ticker, ticker_to_file_map, file_to_tickers, tickersPerFile)
                        chart_to_file_map[chart_name] = file_num
                    
                    if file_num not in file_to_charts:
                        file_to_charts[file_num] = []
                    file_to_charts[file_num].append(chart_name)
                
                all_x_data.append([chart_name, matrix])
                if chart_name in existing_change:
                    all_change_data.append(existing_change[chart_name])
                else:
                    all_change_data.append([0.0] * futureDays)
                all_meta_data.append({
                    'fileName': chart_name,
                    'source': 'existing_kept'
                })
    
    # Track whether we loaded existing data (if so, we should REPLACE file, not append)
    has_existing_data = len(existing_x) > 0
    
    # Track index of first new item so existing data isn't re-appended
    last_flush_index = len(all_x_data)
    
    # Now check if there are new charts to process
    # If not, we'll still save existing data (don't return early)
    if not charts_to_process:
        print("No new charts to process, but will save existing data.")
    
    # Preload and validate chart paths (only if there are charts to process)
    if charts_to_process:
        chart_names_to_process = [name for name, _ in charts_to_process]
        valid_paths = preload_chart_paths(chartsFolderPath, fileExtension, chart_names_to_process)
        
        # Filter to only valid charts
        charts_to_process = [(name, data) for name, data in charts_to_process if name in valid_paths]
        print(f"Charts with valid files: {len(charts_to_process)}")
    
    # Process in batches (only if there are charts to process)
    total_batches = (len(charts_to_process) + batchSize - 1) // batchSize if charts_to_process else 0
    processed_count = 0
    failed_count = 0
    failure_reasons = {}
    
    if charts_to_process:
        print(f"Processing {len(charts_to_process)} charts in {total_batches} batches of {batchSize}")
        
        # Report initial progress
        if progress_callback:
            progress_callback({
                'phase': 'processing',
                'current_batch': 0,
                'total_batches': total_batches,
                'processed_count': len(existing_x),
                'total_to_process': len(charts_to_process),
                'failed_count': 0
            })
        
        # Choose processing method
        if use_multiprocessing and len(charts_to_process) > 1000:
            print("Using multiprocessing for better performance...")
            process_func = process_chart_optimized
        else:
            print("Using threading for smaller datasets...")
            process_func = process_chart_optimized
    
    for batch_idx in range(total_batches):
        batch_start_time = time.time()
        start_idx = batch_idx * batchSize
        end_idx = min(start_idx + batchSize, len(charts_to_process))
        batch_charts = charts_to_process[start_idx:end_idx]
        
        print(f"\nProcessing batch {batch_idx + 1}/{total_batches} ({len(batch_charts)} charts)")
        
        # Prepare arguments for processing
        process_args = [
            (chart_name, chart_data, lookbackDays, chartsFolderPath, fileExtension)
            for chart_name, chart_data in batch_charts
        ]
        
        # Process batch
        actual_workers = min(maxWorkers, len(batch_charts))
        
        if use_multiprocessing and len(batch_charts) > 100:
            # Use multiprocessing for large batches
            with ProcessPoolExecutor(max_workers=actual_workers) as executor:
                results = list(executor.map(process_func, process_args))
        else:
            # Use threading for smaller batches
            with ThreadPoolExecutor(max_workers=actual_workers) as executor:
                results = list(executor.map(process_func, process_args))
        
        # Process results
        batch_processed = 0
        batch_failed = 0
        
        for chart_name, matrix, success, error in results:
            if success and matrix is not None:
                # Assign file number if using multi-file mode
                if tickersPerFile and tickersPerFile > 0:
                    ticker = chart_name.split("_")[0].upper()
                    file_num = _assign_ticker_to_file(ticker, ticker_to_file_map, file_to_tickers, tickersPerFile)
                    chart_to_file_map[chart_name] = file_num
                    if file_num not in file_to_charts:
                        file_to_charts[file_num] = []
                    file_to_charts[file_num].append(chart_name)
                
                all_x_data.append([chart_name, matrix])
                all_change_data.append(all_changes.get(chart_name, [0.0] * futureDays))
                all_meta_data.append({
                    'fileName': chart_name,
                    'initialDate': graphData[chart_name].get('initialDate'),
                    'asOfDate': graphData[chart_name].get('asOfDate'),
                    'predictionDate': graphData[chart_name].get('predictionDate'),
                    'asOfDateClose': graphData[chart_name].get('asOfDateClose'),
                    'predictionClose': graphData[chart_name].get('predictionClose'),
                    'change': graphData[chart_name].get('change'),
                    'source': 'new'
                })
                processed_count += 1
                batch_processed += 1
            else:
                failed_count += 1
                batch_failed += 1
                reason = error or "Unknown error"
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
        
        batch_time = time.time() - batch_start_time
        charts_per_second = len(batch_charts) / batch_time if batch_time > 0 else 0
        
        print(f"Batch {batch_idx + 1} completed: {batch_processed} processed, {batch_failed} failed")
        print(f"Batch time: {batch_time:.2f}s, Speed: {charts_per_second:.1f} charts/sec")
        
        # Report batch progress
        if progress_callback:
            progress_callback({
                'phase': 'processing',
                'current_batch': batch_idx + 1,
                'total_batches': total_batches,
                'processed_count': len(existing_x) + processed_count,
                'total_to_process': len(charts_to_process),
                'failed_count': failed_count,
                'charts_per_second': charts_per_second
            })
        
        # Flush partial results to disk for crash resilience
        if flushEveryBatches and ((batch_idx + 1) % flushEveryBatches == 0):
            try:
                pmf = processedMetaFile
                if pmf is None and processedXFile:
                    pmf = processedXFile.replace('processedX', 'processedMeta').replace('.npy', '.json')
                
                # Handle multi-file mode vs single-file mode
                if tickersPerFile and tickersPerFile > 0:
                    # Multi-file mode: save all files
                    # Group charts by file number
                    file_to_x_data = {}
                    file_to_indices = {}
                    
                    for idx, (chart_name, matrix) in enumerate(all_x_data):
                        file_num = chart_to_file_map.get(chart_name)
                        if file_num is None:
                            ticker = chart_name.split("_")[0].upper()
                            file_num = _assign_ticker_to_file(ticker, ticker_to_file_map, file_to_tickers, tickersPerFile)
                            chart_to_file_map[chart_name] = file_num
                        
                        if file_num not in file_to_x_data:
                            file_to_x_data[file_num] = []
                            file_to_indices[file_num] = []
                        
                        file_to_x_data[file_num].append([chart_name, matrix])
                        file_to_indices[file_num].append(idx)
                    
                    # Save each file
                    for file_num in sorted(file_to_x_data.keys()):
                        file_x_data = file_to_x_data[file_num]
                        file_indices = file_to_indices[file_num]
                        file_path = _get_processed_x_file_path(processedXFile, file_num, testMode)
                        if file_path and file_x_data:
                            _atomic_save_np(file_path, np.array(file_x_data, dtype=object), dtype=object)
                    
                    # Save change and meta
                    if processedChangeFile and all_change_data:
                        _atomic_save_np(processedChangeFile, np.array(all_change_data, dtype=np.float32), dtype=float)
                    if pmf and all_meta_data:
                        _save_meta_with_ticker_map(pmf, all_meta_data, ticker_to_file_map)
                    
                    print(f"Flushed progress at batch {batch_idx + 1} (saved {len(file_to_x_data)} files, {len(all_x_data)} total entries)")
                else:
                    # Single-file mode: use original logic
                    if has_existing_data:
                        batch_x_data = all_x_data
                        batch_change_data = all_change_data
                        batch_meta_data = all_meta_data
                        
                        if processedXFile and batch_x_data:
                            _atomic_save_np(processedXFile, np.array(batch_x_data, dtype=object), dtype=object)
                        if processedChangeFile and batch_change_data:
                            _atomic_save_np(processedChangeFile, np.array(batch_change_data, dtype=np.float32), dtype=float)
                        if pmf and batch_meta_data:
                            _atomic_save_json(pmf, batch_meta_data)
                        
                        print(f"Flushed progress at batch {batch_idx + 1} (saved complete dataset: {len(batch_x_data)} entries)")
                    else:
                        batch_x_data = all_x_data[last_flush_index:]
                        batch_change_data = all_change_data[last_flush_index:]
                        batch_meta_data = all_meta_data[last_flush_index:]

                        if processedXFile and batch_x_data:
                            _atomic_append_np(batch_x_data, processedXFile, dtype=object)
                        if processedChangeFile and batch_change_data:
                            _atomic_append_np(batch_change_data, processedChangeFile, dtype=float)
                        if pmf and batch_meta_data:
                            _atomic_append_json(batch_meta_data, pmf)

                        last_flush_index = len(all_x_data)
                        print(f"Flushed progress at batch {batch_idx + 1} (append: {len(batch_x_data)} new entries)")
            except Exception as e:
                print(f"Warning: failed to flush batch {batch_idx + 1}: {e}")
    
    # Save final results
    if all_x_data:
        save_start = time.time()

        if processedMetaFile is None and processedXFile:
            processedMetaFile = processedXFile.replace('processedX', 'processedMeta').replace('.npy', '.json')

        # Handle multi-file mode vs single-file mode
        if tickersPerFile and tickersPerFile > 0:
            # Multi-file mode: group charts by file number
            print(f"Saving in multi-file mode ({tickersPerFile} tickers per file)...")
            
            # Group charts by file number
            file_to_x_data = {}  # file_num -> list of [chart_name, matrix]
            file_to_indices = {}  # file_num -> list of indices in all_x_data
            
            for idx, (chart_name, matrix) in enumerate(all_x_data):
                file_num = chart_to_file_map.get(chart_name)
                if file_num is None:
                    # Fallback: assign ticker to a file
                    ticker = chart_name.split("_")[0].upper()
                    file_num = _assign_ticker_to_file(ticker, ticker_to_file_map, file_to_tickers, tickersPerFile)
                    chart_to_file_map[chart_name] = file_num
                
                if file_num not in file_to_x_data:
                    file_to_x_data[file_num] = []
                    file_to_indices[file_num] = []
                
                file_to_x_data[file_num].append([chart_name, matrix])
                file_to_indices[file_num].append(idx)
            
            # Save each file separately
            for file_num in sorted(file_to_x_data.keys()):
                file_x_data = file_to_x_data[file_num]
                file_indices = file_to_indices[file_num]
                file_change_data = [all_change_data[idx] for idx in file_indices]
                
                file_path = _get_processed_x_file_path(processedXFile, file_num, testMode)
                if file_path and file_x_data:
                    _atomic_save_np(file_path, np.array(file_x_data, dtype=object), dtype=object)
                    print(f"  Saved {len(file_x_data)} charts to {os.path.basename(file_path)}")
            
            # Save change data as single file (all charts)
            if processedChangeFile and all_change_data:
                _atomic_save_np(processedChangeFile, np.array(all_change_data, dtype=np.float32), dtype=float)
            
            # Save metadata with tickerFileMap
            if processedMetaFile and all_meta_data:
                _save_meta_with_ticker_map(processedMetaFile, all_meta_data, ticker_to_file_map)
                print(f"Saved metadata with tickerFileMap to {processedMetaFile} ({len(all_meta_data)} entries, {len(ticker_to_file_map)} tickers)")
        else:
            # Single-file mode: use original logic
            if has_existing_data:
                # Save complete dataset (existing + new)
                if processedXFile and all_x_data:
                    _atomic_save_np(processedXFile, np.array(all_x_data, dtype=object), dtype=object)
                if processedChangeFile and all_change_data:
                    _atomic_save_np(processedChangeFile, np.array(all_change_data, dtype=np.float32), dtype=float)
                
                if processedMetaFile and all_meta_data:
                    _atomic_save_json(processedMetaFile, all_meta_data)
                    print(f"Saved complete metadata to {processedMetaFile} ({len(all_meta_data)} entries)")
            else:
                # No existing data loaded, safe to append remaining data
                remaining_x = all_x_data[last_flush_index:]
                remaining_change = all_change_data[last_flush_index:]
                remaining_meta = all_meta_data[last_flush_index:]

                if processedXFile and remaining_x:
                    _atomic_append_np(remaining_x, processedXFile, dtype=object)

                if processedChangeFile and remaining_change:
                    _atomic_append_np(remaining_change, processedChangeFile, dtype=float)

                if processedMetaFile and remaining_meta:
                    _atomic_append_json(remaining_meta, processedMetaFile)
                    print(f"Saved metadata to {processedMetaFile}")
        
        save_time = time.time() - save_start
        print(f"Save time: {save_time:.2f}s")
    
    total_time = time.time() - start_time
    total_charts_processed = len(existing_x) + processed_count
    overall_speed = total_charts_processed / total_time if total_time > 0 else 0
    
    print(f"\n✅ Processing complete!")
    print(f"Total time: {total_time:.2f}s")
    print(f"Total entries: {total_charts_processed}")
    print(f"New entries processed: {processed_count}")
    print(f"Failed: {failed_count}")
    print(f"Overall speed: {overall_speed:.1f} charts/sec")
    
    if failure_reasons:
        print("Failure reasons:")
        for reason, count in failure_reasons.items():
            print(f"  - {reason}: {count}")
    
    return {
        'processed_count': processed_count,
        'total_charts': len(graphData),
        'skipped_count': len(graphData) - total_charts_processed,
        'failed_count': failed_count,
        'processing_time': total_time,
        'charts_per_second': overall_speed,
        'batch_size_used': batchSize,
        'workers_used': maxWorkers
    }
