# FinanceML

Compact chart ML pipeline package extracted from a larger MachineLearningServer codebase.

It covers:

- chart generation from Financial Modeling Prep (FMP) price data
- chart processing into NumPy training arrays (including numbered shards)
- PyTorch model training for up/down direction prediction

Generated artifacts (chart PNGs, processed arrays, model checkpoints) are intentionally excluded from the package.

## Setup

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Set the FMP API key:

```bash
# PowerShell
$env:FMP_API_KEY="your_api_key"
```

`.env.example` lists the expected variable.

Run all commands from the repo root (`FinanceML/`).

## Pipeline

Default project name in examples: `basic5D-5` (5-day lookback / 5-day future horizon).

### 1) Generate charts

Single run:

```bash
python app/scripts/generate_charts.py \
  --project basic5D-5 \
  --tickers-file app/scripts/tickers.txt \
  --lookback-days 5
```

Large ticker lists (batch wrapper):

```bash
python app/scripts/generate_charts_batch.py \
  --project basic5D-5 \
  --tickers-file app/scripts/tickers.txt \
  --batch-size 10 \
  --lookback-days 5
```

### 2) Process charts into arrays

Standard process (writes numbered shards under `processedFiles/` by default):

```bash
python app/scripts/process_charts_updated.py \
  --project basic5D-5 \
  --lookback-days 5 \
  --future-days 5
```

Very large chart folders (scan once, then process in chunks):

```bash
python app/scripts/process_charts_chunked.py \
  --project basic5D-5 \
  --chunk-size 100000
```

Migrate legacy root `processedX.npy` / `processedChange.npy` / `processedMeta.json` into shards:

```bash
python app/scripts/split_processed_into_shards.py --project basic5D-5
```

### 3) Train model

```bash
python app/scripts/train_model.py \
  --project basic5D-5 \
  --future-days 5 \
  --model improved \
  --epochs 1000
```

Available `--model` values: `model`, `model20d`, `improved`, `multiscale`, `hermes`, `hermesfocal`.

Useful optional flags:

- `--resume path/to/checkpoint.pt` — continue training
- `--ticker-list path/to/tickers.txt` — filter training universe
- `--balanced` — balance up/down classes when sampling
- `--tensorboard` — log metrics (requires `tensorboard`)
- `--temperature-scale` — fit temperature on validation logits

## Scripts

| Script | Purpose |
|---|---|
| `app/scripts/generate_charts.py` | Fetch FMP prices and create chart PNGs |
| `app/scripts/generate_charts_batch.py` | Run chart generation in ticker batches |
| `app/scripts/process_charts_updated.py` | Convert charts → processed X/change/meta (shard-aware) |
| `app/scripts/process_charts_chunked.py` | Chunked wrapper for huge chart folders |
| `app/scripts/split_processed_into_shards.py` | Split legacy processed files into shards |
| `app/scripts/train_model.py` | Train / resume PyTorch classifier |

Use `python app/scripts/<script>.py --help` for full flags.

## Outputs

Paths are derived from `app/commonPyLib/helpers/file.py` and write under `app/files/mlChart/...`:

```text
app/files/mlChart/
  rawData/                         # temporary ticker CSVs
  devProject/<project>/
    charts/                        # chart PNGs
    processedFiles/                # preferred shard outputs
      processedX1.npy
      processedChange1.npy
      processedMeta1.json
      manifest.json
    processedX.npy                 # legacy single-file mode / test mode
    processedChange.npy
    processedMeta.json
  models/
    5 Days/ or 20 Days/            # checkpoints + metadata JSON
```

## Notes

- This package keeps the pipeline compact for GitHub; trading, IBKR, and cluster-backtest tooling from the full server are not included.
- Shard mode is the default for production processing; `--test-mode` still writes single `*-test` files.
- Windows process pools are capped around 60 workers in the processing scripts.
