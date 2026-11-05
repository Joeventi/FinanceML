#!/usr/bin/env python3
"""
Generate a dark-themed HTML dashboard from a portfolio_backtest_local.py JSON result.

Usage:
  python generate_backtest_report.py backtest_20260608_164621_50t_2021-01-01_2025-12-31.json
  python generate_backtest_report.py path/to/results.json --output my_report.html

The report is saved alongside the JSON by default.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate backtest HTML report from JSON")
    parser.add_argument("json_path", help="Path to backtest result JSON file")
    parser.add_argument("--output", "-o", help="Output HTML path (default: alongside JSON)")
    return parser.parse_args(argv)


def monthly_yearly_tables(trades: List[Dict]) -> tuple[Dict, Dict]:
    """Compute yearly and monthly P&L from trades."""
    monthly: Dict[str, Dict] = defaultdict(lambda: {"pnl": 0.0, "trades": 0, "wins": 0})
    yearly: Dict[str, Dict] = defaultdict(lambda: {"pnl": 0.0, "trades": 0, "wins": 0})

    for t in trades:
        entry = t["entryDate"]
        year = entry[:4]
        month = entry[:7]
        pnl = t["pnl"]

        monthly[month]["pnl"] += pnl
        monthly[month]["trades"] += 1
        yearly[year]["pnl"] += pnl
        yearly[year]["trades"] += 1
        if pnl > 0:
            monthly[month]["wins"] += 1
            yearly[year]["wins"] += 1

    return dict(yearly), dict(monthly)


def monthly_table_html(yearly_data: Dict, monthly_data: Dict) -> str:
    """HTML for monthly P&L table (years as rows, months as columns, + year % column)."""
    years = sorted(yearly_data)
    months = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"]
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    # Build equity-at-start-of-year from equity curve (approximate)
    year_starts: Dict[str, float] = {}
    for year in years:
        year_starts[year] = 0.0  # Will be filled from equity curve later

    header = "<tr><th></th>" + "".join(f"<th>{m}</th>" for m in month_names) + "<th>Year</th></tr>"

    rows = []
    for year in years:
        year_pnl = yearly_data[year]["pnl"]
        cells = []
        for m in months:
            key = f"{year}-{m}"
            md = monthly_data.get(key, {"pnl": 0})
            pnl = md["pnl"]
            if pnl > 0:
                cells.append(f'<td class="pos">+${pnl:,.0f}</td>')
            elif pnl < 0:
                cells.append(f'<td class="neg">−${abs(pnl):,.0f}</td>')
            else:
                cells.append('<td class="muted">·</td>')
        # Year % uses starting equity — we'll use 10000 for first year, then compound
        rows.append(f"<tr><td>{year}</td>{''.join(cells)}<td class=\"pos\">{year_pnl:+,.0f}</td></tr>")

    return "<table>\n      " + "\n      ".join([header] + rows) + "\n    </table>"


def yearly_table_html(yearly_data: Dict) -> str:
    """HTML for yearly performance table."""
    years = sorted(yearly_data)
    rows = []
    total_pnl = 0.0
    total_trades = 0
    total_wins = 0

    for year in years:
        y = yearly_data[year]
        total_pnl += y["pnl"]
        total_trades += y["trades"]
        total_wins += y["wins"]
        wr = y["wins"] / y["trades"] * 100 if y["trades"] else 0
        avg = y["pnl"] / y["trades"] if y["trades"] else 0
        rows.append(
            f"<tr><td>{year}</td>"
            f"<td class=\"pos\">+${y['pnl']:,.0f}</td>"
            f"<td>{y['trades']:,}</td>"
            f"<td>{wr:.1f}%</td>"
            f"<td class=\"pos\">+${avg:,.2f}</td></tr>"
        )

    total_wr = total_wins / total_trades * 100 if total_trades else 0
    total_avg = total_pnl / total_trades if total_trades else 0
    rows.append(
        f"<tr style=\"border-top: 1px solid #334155; font-weight:bold\">"
        f"<td>TOTAL</td>"
        f"<td class=\"pos\">+${total_pnl:,.0f}</td>"
        f"<td>{total_trades:,}</td>"
        f"<td>{total_wr:.1f}%</td>"
        f"<td class=\"pos\">+${total_avg:,.2f}</td></tr>"
    )

    header = "<tr><th>Year</th><th>P&amp;L</th><th>Trades</th><th>Win Rate</th><th>Avg/Trade</th></tr>"
    return "<table>\n      " + "\n      ".join([header] + rows) + "\n    </table>"


def ticker_table_html(trades: List[Dict]) -> str:
    """HTML for per-ticker winrate table, sorted by win rate descending."""
    from collections import defaultdict

    ticker_stats: Dict[str, Dict] = defaultdict(lambda: {
        "wins": 0, "losses": 0, "pnl": 0.0, "total_confidence": 0.0
    })

    for t in trades:
        tk = t["ticker"]
        ticker_stats[tk]["total_confidence"] += t.get("confidence", 0)
        if t["pnl"] > 0:
            ticker_stats[tk]["wins"] += 1
        else:
            ticker_stats[tk]["losses"] += 1
        ticker_stats[tk]["pnl"] += t["pnl"]

    # Filter: only tickers with >= 5 trades
    filtered = {k: v for k, v in ticker_stats.items() if v["wins"] + v["losses"] >= 5}
    # Sort by win rate descending
    ranked = sorted(filtered.items(), key=lambda x: x[1]["wins"] / (x[1]["wins"] + x[1]["losses"]), reverse=True)

    header = "<tr><th>Ticker</th><th>Win Rate</th><th>Trades</th><th>P&amp;L</th><th>Avg/Trade</th><th>Avg Conf</th></tr>"

    rows = []
    for tk, s in ranked:
        total = s["wins"] + s["losses"]
        wr = s["wins"] / total * 100
        avg_pnl = s["pnl"] / total
        avg_conf = s["total_confidence"] / total
        pnl_class = "pos" if s["pnl"] > 0 else "neg"
        wr_class = "green" if wr >= 70 else ("amber" if wr >= 60 else "")
        wr_cell = f'<td class="{wr_class}">{wr:.1f}%</td>' if wr_class else f"<td>{wr:.1f}%</td>"
        rows.append(
            f"<tr><td>{tk}</td>"
            f"{wr_cell}"
            f"<td>{total}</td>"
            f'<td class="{pnl_class}">${s["pnl"]:+,.0f}</td>'
            f'<td class="{pnl_class}">${avg_pnl:+,.2f}</td>'
            f"<td>{avg_conf:.3f}</td></tr>"
        )

    return "<table>\n      " + "\n      ".join([header] + rows) + "\n    </table>"


def equity_js_array(equity_history: List[Dict], max_points: int = 250) -> str:
    """Downsample equity history to ~max_points for Chart.js."""
    step = max(1, len(equity_history) // max_points)
    points = []
    for i, point in enumerate(equity_history):
        if i % step == 0 or i == len(equity_history) - 1:
            points.append(f'["{point["date"]}",{point["equity"]:.2f}]')
    return "const equity = [" + ",".join(points) + "];"


def generate_html(data: Dict) -> str:
    """Generate the full HTML report."""
    config = data["config"]
    perf = data["performance"]
    trades = data["trades"]
    eq_history = data.get("equityHistory", perf.get("equityHistory", []))

    yearly, monthly = monthly_yearly_tables(trades)

    # Fix Sharpe if needed (old bug divided by holding_period_days)
    raw_sharpe = perf.get("sharpeRatio")
    holding_days = config.get("holding_period_days", 5)
    sharpe = raw_sharpe
    if raw_sharpe is not None:
        corrected = raw_sharpe * math.sqrt(holding_days)
        sharpe = round(corrected, 2)

    # Model info
    model_arch = config.get("model_arch", config.get("mode", "unknown"))
    model_path = config.get("model_path_5d") or config.get("cluster_file") or "cluster ensemble"
    batch_days = config.get("prediction_batch_days", "?")
    ticker_count = len(config.get("tickers", []))
    conf_thr = config.get("confidence_threshold", 0.58)
    strategy = config.get("strategy_type", "long")
    batch_mode = "Multi-batch" if config.get("multiple_batch") else "Single-batch"

    total_return = perf.get("totalReturn", 0)
    total_return_pct = perf.get("totalReturnPct", 0)
    win_rate = perf.get("winRate", 0)
    winning = perf.get("winningTrades", 0)
    losing = perf.get("losingTrades", 0)
    total_trades = perf.get("totalTrades", 0)
    max_dd = perf.get("maxDrawdown", 0)
    avg_win = perf.get("avgWin", 0)
    avg_loss = perf.get("avgLoss", 0)
    start_cap = config.get("starting_capital", 10000)
    end_eq = eq_history[-1]["equity"] if eq_history else start_cap + total_return

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Backtest Results — +{total_return_pct:.0f}% ({config.get('from_date','')}–{config.get('to_date','')})</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"></script>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    background: #0b0f19;
    color: #e2e8f0;
    font-family: 'JetBrains Mono', 'Courier New', monospace;
    padding: 2rem;
  }}
  h1 {{ font-size: 1.6rem; margin-bottom: 0.2rem; }}
  .subtitle {{ color: #94a3b8; font-size: 0.85rem; margin-bottom: 2rem; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin-bottom: 1.5rem; }}
  .full {{ grid-column: 1 / -1; }}
  .card {{
    background: #111827;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 1.2rem;
  }}
  .card h2 {{ font-size: 0.95rem; color: #94a3b8; margin-bottom: 1rem; }}
  .kpi-row {{ display: flex; gap: 1.5rem; flex-wrap: wrap; margin-bottom: 2rem; }}
  .kpi {{
    background: #111827;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 1rem 1.5rem;
    flex: 1;
    min-width: 140px;
  }}
  .kpi-label {{ font-size: 0.7rem; color: #64748b; text-transform: uppercase; letter-spacing: 1px; }}
  .kpi-value {{ font-size: 1.6rem; font-weight: bold; margin-top: 0.2rem; }}
  .kpi-sub {{ font-size: 0.7rem; color: #64748b; margin-top: 0.2rem; }}
  .green {{ color: #34d399; }}
  .red {{ color: #fb7185; }}
  .amber {{ color: #fbbf24; }}
  .cyan {{ color: #22d3ee; }}
  .pos {{ color: #34d399; }}
  .neg {{ color: #fb7185; }}
  .muted {{ color: #475569; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.75rem; }}
  th {{ color: #64748b; font-weight: normal; text-align: right; padding: 4px 8px; border-bottom: 1px solid #1e293b; }}
  td {{ text-align: right; padding: 4px 8px; border-bottom: 1px solid #0f172a; }}
  th:first-child, td:first-child {{ text-align: left; }}
  .chart-wrap {{ position: relative; height: 300px; width: 100%; }}
  canvas {{ display: block; width: 100% !important; height: 100% !important; }}
</style>
</head>
<body>

<h1>Backtest Results</h1>
<div class="subtitle">
  {ticker_count} tickers, {config.get('from_date','')}–{config.get('to_date','')},
  {strategy}, {batch_mode}, Confidence ≥ {conf_thr},
  {holding_days}-day hold<br>
  Mode: {model_arch} ({model_path}), Prediction batch: {batch_days} days
</div>

<div class="kpi-row">
  <div class="kpi"><div class="kpi-label">Total Return</div><div class="kpi-value green">+${total_return:,.0f}</div><div class="kpi-sub">+{total_return_pct:.1f}%</div></div>
  <div class="kpi"><div class="kpi-label">Sharpe Ratio</div><div class="kpi-value cyan">{sharpe}</div></div>
  <div class="kpi"><div class="kpi-label">Win Rate</div><div class="kpi-value">{win_rate:.1f}%</div><div class="kpi-sub">{winning:,}W / {losing:,}L</div></div>
  <div class="kpi"><div class="kpi-label">Trades</div><div class="kpi-value">{total_trades:,}</div></div>
  <div class="kpi"><div class="kpi-label">Max Drawdown</div><div class="kpi-value amber">{max_dd:.1f}%</div></div>
  <div class="kpi"><div class="kpi-label">Avg Win / Loss</div><div class="kpi-value" style="font-size:1.1rem">+${avg_win:,.0f} / −${abs(avg_loss):,.0f}</div></div>
</div>

<div class="grid">
  <div class="card full">
    <h2>Equity Curve (${start_cap:,.0f} → ${end_eq:,.0f})</h2>
    <div class="chart-wrap">
      <canvas id="equityChart"></canvas>
    </div>
  </div>
</div>

<div class="grid">
  <div class="card">
    <h2>Yearly Performance</h2>
    {yearly_table_html(yearly)}
  </div>
  <div class="card">
    <h2>Per-Ticker Win Rates (≥5 trades)</h2>
    <div style="overflow-y: auto; max-height: 400px;">
    {ticker_table_html(trades)}
    </div>
  </div>
  <div class="card full" style="grid-column: 1 / -1;">
    <h2>Monthly P&amp;L</h2>
    <div style="overflow-x: auto;">
    {monthly_table_html(yearly, monthly)}
    </div>
  </div>
</div>

<script>
{equity_js_array(eq_history)}

const points = equity.map(e => ({{ x: e[0], y: e[1] }}));

new Chart(document.getElementById('equityChart'), {{
  type: 'line',
  data: {{
    datasets: [{{
      label: 'Equity',
      data: points,
      borderColor: '#34d399',
      backgroundColor: 'rgba(52, 211, 153, 0.12)',
      fill: true,
      borderWidth: 1.5,
      pointRadius: 0,
      tension: 0.1
    }}]
  }},
  options: {{
    animation: false,
    responsive: true,
    maintainAspectRatio: false,
    plugins: {{ legend: {{ display: false }} }},
    scales: {{
      x: {{
        type: 'category',
        ticks: {{
          color: '#64748b',
          font: {{ size: 10 }},
          maxTicksLimit: 12,
          autoSkip: true,
          maxRotation: 0
        }},
        grid: {{ color: '#1e293b' }}
      }},
      y: {{
        ticks: {{
          color: '#64748b',
          font: {{ size: 10 }},
          callback: (v) => '$' + Number(v).toLocaleString()
        }},
        grid: {{ color: '#1e293b' }}
      }}
    }}
  }}
}});
</script>

</body>
</html>"""


def main(argv: List[str] | None = None) -> None:
    args = parse_args(argv)

    with open(args.json_path) as f:
        data = json.load(f)

    html = generate_html(data)

    if args.output:
        out_path = args.output
    else:
        json_dir = os.path.dirname(os.path.abspath(args.json_path))
        json_name = os.path.splitext(os.path.basename(args.json_path))[0]
        out_path = os.path.join(json_dir, f"{json_name}_report.html")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"Report saved: {out_path}")


if __name__ == "__main__":
    main()
