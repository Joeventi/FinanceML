import numpy as np
import os
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple, Optional, Any
from commonPyLib.mlChart.transformOneImage import transformOneImage


def load_existing_processed_data(processedXFile: Optional[str], processedChangeFile: Optional[str], testMode: bool = False) -> Tuple[Dict[str, np.ndarray], Dict[str, List[float]]]:
    """Load existing processed data and return as dictionaries for quick lookup."""
    existing_x = {}
    existing_change = {}
    
    # For test mode, only load test files (don't load production files)
    # For normal mode, load from non-test files (remove -test suffix if present)
    x_file_to_load = processedXFile
    change_file_to_load = processedChangeFile
    
    if not testMode and processedXFile:
        # For normal mode, load from non-test files (remove -test suffix if present)
        x_file_to_load = processedXFile.replace('-test.npy', '.npy')
        if processedChangeFile:
            change_file_to_load = processedChangeFile.replace('-test.npy', '.npy')
    
    if x_file_to_load and os.path.exists(x_file_to_load):
        try:
            x_data = np.load(x_file_to_load, allow_pickle=True)
            # Check if this is the new V2 format [[[chart_name], [matrix]], ...]
            if len(x_data) > 0 and isinstance(x_data[0], (list, np.ndarray)) and len(x_data[0]) == 2:
                # New V2 format
                for item in x_data:
                    if len(item) >= 2:
                        chart_name = item[0]
                        matrix = item[1]
                        existing_x[chart_name] = matrix
                print(f"Loaded {len(existing_x)} existing V2 X entries from {x_file_to_load}")
            else:
                # Old format - skip loading to avoid compatibility issues
                print(f"Skipping old format X file {x_file_to_load} (incompatible with V2)")
        except Exception as e:
            print(f"Warning: Could not load existing X file {x_file_to_load}: {e}")
    
    if change_file_to_load and os.path.exists(change_file_to_load):
        try:
            change_data = np.load(change_file_to_load, allow_pickle=True)
            # Check if we have a V2 metadata file to map indices to chart names
            meta_file = change_file_to_load.replace('processedChange', 'processedMeta').replace('.npy', '.json')
            if os.path.exists(meta_file):
                with open(meta_file, 'r') as f:
                    meta_data = json.load(f)
                # Check if this looks like V2 format (should have 'source' field)
                if len(meta_data) > 0 and 'source' in meta_data[0]:
                    for i, meta in enumerate(meta_data):
                        if i < len(change_data) and 'fileName' in meta:
                            existing_change[meta['fileName']] = change_data[i].tolist()
                    print(f"Loaded {len(existing_change)} existing V2 change entries from {change_file_to_load}")
                else:
                    print(f"Skipping old format change file {change_file_to_load} (incompatible with V2)")
            else:
                print(f"No metadata file found for {change_file_to_load}, skipping change data loading")
        except Exception as e:
            print(f"Warning: Could not load existing change file {change_file_to_load}: {e}")
    
    return existing_x, existing_change


def calculate_future_changes(graphData: Dict[str, Any], futureDays: int) -> Dict[str, List[float]]:
    """Calculate percentage changes for each future day for all charts."""
    changes = {}
    
    for chart_name, data in graphData.items():
        # Get the base close price (as of date)
        base_close = data['asOfDateClose']
        
        # Calculate changes for each future day
        future_changes = []
        dataObj = data['dataObj']
        close_prices = dataObj['close']
        
        # The lookback period ends at the "as of date", future days start after that
        lookback_days = len(close_prices) - futureDays
        
        for day in range(1, futureDays + 1):
            if lookback_days + day - 1 < len(close_prices):
                future_close = close_prices[lookback_days + day - 1]
                change_pct = ((future_close - base_close) / base_close) * 100
                future_changes.append(change_pct)
            else:
                future_changes.append(0.0)  # No data available
        
        changes[chart_name] = future_changes
    
    return changes


def process_one_chart(chart_name: str, chart_data: Dict[str, Any], lookbackDays: int, 
                     chartsFolderPath: str, fileExtension: str = ".png") -> Tuple[Optional[np.ndarray], bool, Optional[str]]:
    """Process a single chart and return its matrix representation."""
    try:
        vectorImage = transformOneImage(lookbackDays, chart_name, chartsFolderPath, fileExtension)
        # Convert tensor to numpy array to ensure consistent format
        if hasattr(vectorImage, 'numpy'):
            vectorImage = vectorImage.numpy()
        elif hasattr(vectorImage, 'detach'):
            vectorImage = vectorImage.detach().numpy()
        return vectorImage, True, None
    except Exception as e:
        return None, False, str(e)


def chartDataTransformersV2(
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
    batchSize: int = 100,
    testMode: bool = False,
    progress_callback: Optional[callable] = None,
    flushEveryBatches: int = 1,
):
    """
    New chart transformer that uses multidimensional arrays:
    - processedX: [[[chart_name], [matrix]], [[chart_name], [matrix]], ...]
    - processedChange: [[day1_change, day2_change, ...], [day1_change, day2_change, ...], ...]
    - Processes in batches and skips existing entries
    """
    
    print(f"Total charts to process: {len(graphData)}")
    print(f"Charts folder: {chartsFolderPath}")
    print(f"Batch size: {batchSize}")
    
    # Load existing processed data
    existing_x, existing_change = load_existing_processed_data(processedXFile, processedChangeFile, testMode)
    
    # Calculate future changes for all charts
    print("Calculating future changes...")
    all_changes = calculate_future_changes(graphData, futureDays)
    
    # Filter out charts that already exist and meet threshold
    charts_to_process = []
    for chart_name, chart_data in graphData.items():
        # Skip if already processed
        if chart_name in existing_x and chart_name in existing_change:
            continue
            
        # Check threshold
        if threshold > 0:
            change_pct = abs(chart_data['change'] * 100)  # Convert to percentage
            if change_pct < threshold:
                continue
        
        charts_to_process.append((chart_name, chart_data))
    
    print(f"Charts already processed: {len(existing_x)}")
    print(f"Charts to process: {len(charts_to_process)}")
    
    if not charts_to_process:
        print("No new charts to process!")
        return
    
    # Check which charts exist in the folder
    existing_chart_files = set(f.split('.')[0] for f in os.listdir(chartsFolderPath) if f.endswith(fileExtension))
    missing_charts = set(name for name, _ in charts_to_process) - existing_chart_files
    if missing_charts:
        print(f"Warning: {len(missing_charts)} chart files are missing from {chartsFolderPath}")
        print("First 5 missing:", list(missing_charts)[:5])
    
    # Process in batches
    all_x_data = []
    all_change_data = []
    all_meta_data = []
    
    # Add existing data first, but only for charts that are in the current graphData
    current_chart_names = set(graphData.keys())
    for chart_name, matrix in existing_x.items():
        # Only keep existing data if the chart is still in the current dataset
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
            
            all_meta_data.append({
                'fileName': chart_name,
                'source': 'existing'
            })
        else:
            print(f"Removing obsolete chart from processed data: {chart_name}")
    
    total_batches = (len(charts_to_process) + batchSize - 1) // batchSize
    processed_count = 0
    failed_count = 0
    failure_reasons = {}
    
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
    
    for batch_idx in range(total_batches):
        start_idx = batch_idx * batchSize
        end_idx = min(start_idx + batchSize, len(charts_to_process))
        batch_charts = charts_to_process[start_idx:end_idx]
        
        print(f"\nProcessing batch {batch_idx + 1}/{total_batches} ({len(batch_charts)} charts)")
        
        actual_workers = min(maxWorkers, len(batch_charts))
        
        with ThreadPoolExecutor(max_workers=actual_workers) as executor:
            # Submit all tasks for this batch
            future_to_chart = {
                executor.submit(process_one_chart, chart_name, chart_data, lookbackDays, chartsFolderPath, fileExtension): (chart_name, chart_data)
                for chart_name, chart_data in batch_charts
            }
            
            # Collect results
            for future in future_to_chart:
                chart_name, chart_data = future_to_chart[future]
                try:
                    matrix, success, error = future.result()
                    
                    if success and matrix is not None:
                        # Add to processed data
                        all_x_data.append([chart_name, matrix])
                        all_change_data.append(all_changes.get(chart_name, [0.0] * futureDays))
                        all_meta_data.append({
                            'fileName': chart_name,
                            'initialDate': chart_data.get('initialDate'),
                            'asOfDate': chart_data.get('asOfDate'),
                            'predictionDate': chart_data.get('predictionDate'),
                            'asOfDateClose': chart_data.get('asOfDateClose'),
                            'predictionClose': chart_data.get('predictionClose'),
                            'change': chart_data.get('change'),
                            'source': 'new'
                        })
                        processed_count += 1
                    else:
                        failed_count += 1
                        reason = error or "Unknown error"
                        failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
                        
                except Exception as e:
                    failed_count += 1
                    reason = str(e)
                    failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
        
        print(f"Batch {batch_idx + 1} completed: {processed_count} processed, {failed_count} failed")
        
        # Report batch progress
        if progress_callback:
            progress_callback({
                'phase': 'processing',
                'current_batch': batch_idx + 1,
                'total_batches': total_batches,
                'processed_count': len(existing_x) + processed_count,
                'total_to_process': len(charts_to_process),
                'failed_count': failed_count
            })
        
        # Flush partial results to disk for crash resilience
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
                    with open(temp_meta_file, 'w', encoding='utf-8') as f:
                        json.dump(all_meta_data, f, ensure_ascii=False, indent=2)
                    os.replace(temp_meta_file, pmf)
                    
                print(f"Flushed progress at batch {batch_idx + 1}")
                
                # Force garbage collection after each flush
                import gc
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
    
    # Save results atomically
    if all_x_data:
        if processedXFile:
            # Use object array to handle different matrix shapes
            temp_x_file = processedXFile + '.tmp'
            np.save(temp_x_file, np.array(all_x_data, dtype=object))
            os.replace(temp_x_file, processedXFile)
            print(f"\nSaved {len(all_x_data)} X entries to {processedXFile}")
        
        if processedChangeFile:
            # Change data should be uniform (all same length arrays)
            temp_change_file = processedChangeFile + '.tmp'
            np.save(temp_change_file, np.array(all_change_data))
            os.replace(temp_change_file, processedChangeFile)
            print(f"Saved {len(all_change_data)} change entries to {processedChangeFile}")
        
        # Save metadata
        if processedMetaFile is None and processedXFile:
            processedMetaFile = processedXFile.replace('processedX', 'processedMeta').replace('.npy', '.json')
        
        if processedMetaFile:
            temp_meta_file = processedMetaFile + '.tmp'
            with open(temp_meta_file, 'w', encoding='utf-8') as f:
                json.dump(all_meta_data, f, ensure_ascii=False, indent=2)
            os.replace(temp_meta_file, processedMetaFile)
            print(f"Saved metadata to {processedMetaFile}")
    
    print(f"\nProcessing complete:")
    print(f"Total entries: {len(all_x_data)}")
    print(f"New entries processed: {processed_count}")
    print(f"Failed: {failed_count}")
    
    if failure_reasons:
        print("Failure reasons:")
        for reason, count in failure_reasons.items():
            print(f"  - {reason}: {count}")
