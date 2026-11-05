# FinanceML

Compact chart ML pipeline package extracted from a larger MachineLearningServer codebase.

It covers:

- chart generation from Financial Modeling Prep (FMP) price data
- chart processing into NumPy training arrays (including numbered shards)
- PyTorch model training for up/down direction prediction
- embedding export, clustering, specialist training, and local backtests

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

### 3) Train base model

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

## Clustering workflow

Typical flow after a base model exists:

### 1) Export embeddings

```bash
python app/scripts/process_embeddings.py \
  --project basic5D-5 \
  --checkpoint "app/files/mlChart/models/5 Days/<your-checkpoint>.pt"
```

Writes `processedEmbedding.npy` (and related metadata) under the project folder.

### 2) Cluster embeddings

```bash
python app/scripts/process_clusters.py \
  --project basic5D-5 \
  --k 10
```

Writes `processedCluster.npz` (assignments + centroids). Optional `--min-pct` / `--max-pct` leave weak-move charts unassigned (`cluster_id = -1`).

### 3) Train specialists per cluster

```bash
python app/scripts/train_model.py \
  --project basic5D-5 \
  --model improved \
  --cluster-file "app/files/mlChart/devProject/basic5D-5/processedCluster.npz" \
  --cluster-id 0
```

Repeat for each cluster id you want a specialist for.

### 4) Optional helpers

Find large-move “breaking point” setups:

```bash
python app/scripts/find_breaking_points.py --project basic5D-5 --threshold 5
```

Batch model predictions over processed charts:

```bash
python app/scripts/process_predictions.py \
  --project basic5D-5 \
  --checkpoint "app/files/mlChart/models/5 Days/<your-checkpoint>.pt"
```

Export a cluster ensemble package:

```bash
python app/scripts/export_cluster_ensemble.py \
  --project basic5D-5 \
  --k 10
```

### 5) Local backtests

Cluster-routed backtest:

```bash
python app/scripts/cluster_backtest.py --project basic5D-5 --k 10
```

Similarity / nearest-neighbor style backtest:

```bash
python app/scripts/similarity_backtest.py --project basic5D-5
```

Generic local portfolio backtest engine used by the above:

```bash
python app/scripts/portfolio_backtest_local.py --help
```

HTML/report generation helper:

```bash
python app/scripts/generate_backtest_report.py --help
```

## Scripts

| Script | Purpose |
|---|---|
| `app/scripts/generate_charts.py` | Fetch FMP prices and create chart PNGs |
| `app/scripts/generate_charts_batch.py` | Run chart generation in ticker batches |
| `app/scripts/process_charts_updated.py` | Convert charts → processed X/change/meta (shard-aware) |
| `app/scripts/process_charts_chunked.py` | Chunked wrapper for huge chart folders |
| `app/scripts/split_processed_into_shards.py` | Split legacy processed files into shards |
| `app/scripts/train_model.py` | Train / resume PyTorch classifier (supports `--cluster-file`) |
| `app/scripts/process_embeddings.py` | Export CNN embeddings from a checkpoint |
| `app/scripts/process_clusters.py` | MiniBatch K-Means clustering over embeddings |
| `app/scripts/process_predictions.py` | Run predictions over processed charts |
| `app/scripts/find_breaking_points.py` | Scan for large future-move setups |
| `app/scripts/export_cluster_ensemble.py` | Package cluster specialists into an ensemble |
| `app/scripts/cluster_backtest.py` | Backtest using cluster routing / specialists |
| `app/scripts/similarity_backtest.py` | Similarity-based local backtest |
| `app/scripts/portfolio_backtest_local.py` | Shared local portfolio backtest engine |
| `app/scripts/generate_backtest_report.py` | Generate backtest report output |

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
    processedEmbedding.npy         # from process_embeddings.py
    processedCluster.npz           # from process_clusters.py
  models/
    5 Days/ or 20 Days/            # checkpoints + metadata JSON
app/cache/fmp/                     # optional cached FMP price responses
```

## Notes

- Live IBKR paper-trading scripts from the full server are not included; local backtests are.
- Shard mode is the default for production processing; `--test-mode` still writes single `*-test` files.
- Windows process pools are capped around 60 workers in the processing scripts.
- Clustering requires `scikit-learn` (listed in `requirements.txt`).
