import pandas as pd

def processDataToGraphData(ticker: str, dataPath: str, lookbackDays: int, futureDays: int, isDebug: bool = False) -> dict:
    df = pd.read_csv(dataPath)
    print(f"Total rows in CSV: {len(df)}")
    
    df['movingAverage'] = df['close'].rolling(window = lookbackDays).mean()
    # Count NaN values in moving average
    nan_count = df['movingAverage'].isna().sum()
    print(f"NaN values in moving average: {nan_count}")
    
    dataFrameLength = len(df)
    stopAt = dataFrameLength - (1 + futureDays)
    graphData = {}

    valid_samples = 0
    skipped_samples = 0
    reasons = {
        'insufficient_data': 0,
        'nan_moving_average': 0,
        'beyond_stop_point': 0
    }

    for i in range(lookbackDays * 2, dataFrameLength):
        if i > stopAt:
            reasons['beyond_stop_point'] += 1
            break
            
        stackStartingIndex = i - lookbackDays
        stackEndingIndex = i + futureDays
        stack = df[stackStartingIndex:stackEndingIndex]
        stack.reset_index(drop = True, inplace = True)

        # Check for NaN values in the stack
        if stack['movingAverage'].isna().any():
            reasons['nan_moving_average'] += 1
            continue

        initialDate = stack.loc[0, 'tradingDate']
        asOfDate = stack.loc[lookbackDays - 1, 'tradingDate']
        asOfDateClose = stack.loc[lookbackDays - 1, 'close']
        predictionRowIndex = i + futureDays - 1
        predictionDate = df.loc[predictionRowIndex, 'tradingDate']
        predictionClose = df.loc[predictionRowIndex, 'close']
        change = (predictionClose - asOfDateClose) / asOfDateClose
        
        dataObj = stack.to_dict(orient='list')
        fileName = f"{ticker}_{initialDate}_{asOfDate}_{predictionDate}"
        graphData[fileName] = {
            'initialDate': initialDate,
            'asOfDate': asOfDate,
            'predictionDate': predictionDate,
            'asOfDateClose': asOfDateClose,
            'predictionClose': predictionClose,
            'change': change,
            'dataObj': dataObj,
        }
        valid_samples += 1

        if isDebug:
            if i == 100: break

    # print(f"\nData processing summary for {ticker}:")
    # print(f"Valid samples created: {valid_samples}")
    # print(f"Total samples processed: {dataFrameLength - (lookbackDays * 2)}")
    # print(f"Reasons for skipping samples:")
    # for reason, count in reasons.items():
    #     print(f"  - {reason}: {count}")
    
    return graphData