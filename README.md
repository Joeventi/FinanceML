# ML Pipeline Package

This folder contains only the files needed to run the chart ML pipeline:

- chart creation
- chart processing
- model training

It intentionally excludes generated artifacts such as chart images, model checkpoints, and processed arrays.

## Setup

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Set the Financial Modeling Prep API key:

```bash
# PowerShell
$env:FMP_API_KEY="your_api_key"
```

You can copy `.env.example` as a reference for expected variables.

## Run

Run from the `ml_pipeline_package` folder.

### 1) Generate charts

```bash
python app/scripts/generate_charts.py --project basic5D-5 --tickers-file app/scripts/tickers.txt
```

### 2) Process charts into arrays

```bash
python app/scripts/process_charts_updated.py --project basic5D-5 --lookback-days 5 --future-days 5
```

### 3) Train model

```bash
python app/scripts/train_model.py --project basic5D-5 --future-days 5 --epochs 1000
```

## Notes

- Output paths are derived from `app/commonPyLib/helpers/file.py` and write under `app/files/mlChart/...`.
- Use `python <script> --help` for full flags and options.
