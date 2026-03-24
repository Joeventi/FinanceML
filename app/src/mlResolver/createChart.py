import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Any
import gc
import matplotlib.pyplot as plt

from commonPyLib.mlChart.createOneChart import createOneChart


def processChart(fileName: str, rowData: Dict[str, Any], lookbackDays: int, chartsFolderPath: str, forceClean: bool = False) -> None:            
    try:
        createOneChart(
            tradingDates=rowData["dataObj"]["tradingDate"][0:lookbackDays],
            closes=rowData["dataObj"]["close"][0:lookbackDays],
            volumes=rowData["dataObj"]["volume"][0:lookbackDays],
            opens=rowData["dataObj"]["open"][0:lookbackDays],
            highs=rowData["dataObj"]["high"][0:lookbackDays],
            lows=rowData["dataObj"]["low"][0:lookbackDays],
            movingAverages=rowData["dataObj"]["movingAverage"][0:lookbackDays],
            lookbackDays=lookbackDays,
            folderPath=chartsFolderPath,
            fileName=fileName,
            forceClean=forceClean
        )
    finally:
        # Ensure matplotlib resources are cleaned up
        plt.close('all')
        gc.collect()

def createCharts(
        graphData: dict, 
        lookbackDays: int, 
        chartsFolderPath: str, 
        isDebug: bool, 
        removeExistingFiles: bool = True, 
        isReCreate: bool = False,
        maxWorkers: int = None
    ):
    print(f"[createCharts] Function called with {len(graphData)} entries, maxWorkers={maxWorkers}", flush=True)
    sys.stdout.flush()
    
    # Delete all files and folders in the output directory
    if removeExistingFiles:
        if os.path.exists(chartsFolderPath):
            shutil.rmtree(chartsFolderPath)
        os.makedirs(chartsFolderPath)

    # Ensure charts folder exists
    print(f"[createCharts] Checking charts folder: {chartsFolderPath}", flush=True)
    sys.stdout.flush()
    if not os.path.exists(chartsFolderPath):
        print(f"[createCharts] Creating charts folder...", flush=True)
        sys.stdout.flush()
        os.makedirs(chartsFolderPath, exist_ok=True)
    
    print(f"[createCharts] Getting graphData keys...", flush=True)
    sys.stdout.flush()
    allKeys = list(graphData.keys())
    print(f"[createCharts] Found {len(allKeys)} keys, checking existing charts...", flush=True)
    sys.stdout.flush()
    
    existedKeys = []
    nonExistedKeys = []
    try:
        for filename in os.listdir(chartsFolderPath):
            existedKeys.append(filename.split(".")[0])
    except Exception as e:
        print(f"[createCharts] ERROR listing directory: {e}", flush=True)
        sys.stderr.write(f"[createCharts] ERROR listing directory: {e}\n")
        sys.stderr.flush()
        raise

    for key in allKeys:
        if key not in existedKeys:
            nonExistedKeys.append(key)

    print(f"Total Data: {len(graphData)}", flush=True)
    print(f"Existed Charts: {len(existedKeys)}", flush=True)
    print(f"Non Existed Charts: {len(nonExistedKeys)}", flush=True)
    sys.stdout.flush()

    if len(nonExistedKeys) == 0:
        print("No new charts to create", flush=True)
        return

    allKeys = []
    existedKeys = []

    # Use ProcessPoolExecutor with user-specified maxWorkers
    actual_workers = min(maxWorkers or 1, len(nonExistedKeys))  # Ensure we don't create more processes than needed
    print(f"[createCharts] Starting chart creation with {actual_workers} workers...", flush=True)
    sys.stdout.flush()
    
    print(f"[createCharts] About to initialize ProcessPoolExecutor...", flush=True)
    sys.stdout.flush()
    
    try:
        print(f"[createCharts] Creating ProcessPoolExecutor with {actual_workers} workers...", flush=True)
        sys.stdout.flush()
        with ProcessPoolExecutor(max_workers=actual_workers) as executor:
            print(f"[createCharts] ProcessPoolExecutor created successfully!", flush=True)
            sys.stdout.flush()
            futures = {}
            completed = 0
            total = len(nonExistedKeys)
            
            # Submit all tasks
            print(f"Submitting {total} chart creation tasks...", flush=True)
            sys.stdout.flush()
            
            for fileName in nonExistedKeys:
                future = executor.submit(processChart, fileName, graphData[fileName], lookbackDays, chartsFolderPath, forceClean=True)
                futures[future] = fileName
            
            # Process results as they complete with progress reporting
            print(f"Processing charts...", flush=True)
            sys.stdout.flush()
            
            for future in as_completed(futures):
                fileName = futures[future]
                try:
                    future.result()  # This will raise an exception if the task failed
                    completed += 1
                    if completed % 1000 == 0 or completed == total:
                        print(f"Progress: {completed}/{total} charts created ({100*completed/total:.1f}%)", flush=True)
                        sys.stdout.flush()
                except Exception as exc:
                    print(f"ERROR creating chart {fileName}: {exc}", flush=True)
                    sys.stderr.write(f"ERROR creating chart {fileName}: {exc}\n")
                    sys.stderr.flush()
            
            print(f"Chart creation complete: {completed}/{total} charts created", flush=True)
            sys.stdout.flush()
            
    except Exception as exc:
        print(f"FATAL ERROR in chart creation: {exc}", flush=True)
        import traceback
        traceback.print_exc()
        sys.stderr.write(f"FATAL ERROR in chart creation: {exc}\n")
        sys.stderr.flush()
        raise
    
    # Final cleanup
    plt.close('all')
    gc.collect()