"""
ML chart project resolution (devProject/<name>/project.json).

Supports paper-faithful projects that point charts_dir at a shared paperCharts
folder and set chart_style=paper so transformers skip plot-resize.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from commonPyLib.helpers.file import AppFolderPath


DEFAULT_PROJECT_CONFIG: dict[str, Any] = {
    "chart_style": "mplfinance",  # or "paper"
    "lookback_days": 5,
    "future_days": 5,
}


@dataclass(frozen=True)
class MLChartProject:
    name: str
    project_dir: Path
    charts_dir: Path
    models_dir: Path
    raw_data_dir: Path
    processed_x: Path
    processed_y: Path
    chart_style: str
    lookback_days: int
    future_days: int
    config: dict

    @property
    def is_paper(self) -> bool:
        return self.chart_style.strip().lower() == "paper"

    @property
    def processed_dir(self) -> Path:
        return self.project_dir / "processedFiles"


def _load_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def resolve_ml_chart_project(project_name: str) -> MLChartProject:
    """
    Resolve paths for an ML chart project.

    project.json optional keys:
      chart_style: "mplfinance" | "paper"
      charts_dir: absolute path or path relative to the project folder
                  (e.g. "../basic5D-5/paperCharts")
      lookback_days / future_days: defaults for this project
    """
    base = Path(AppFolderPath.mlChart.devProject) / project_name
    cfg = {**DEFAULT_PROJECT_CONFIG, **_load_json(base / "project.json")}
    cfg["name"] = project_name

    charts_dir_cfg = cfg.get("charts_dir")
    if charts_dir_cfg:
        charts_path = Path(str(charts_dir_cfg))
        if not charts_path.is_absolute():
            charts_path = (base / charts_path).resolve()
    else:
        # Prefer local charts/, else paperCharts/ if present
        local_charts = base / "charts"
        local_paper = base / "paperCharts"
        if local_charts.exists():
            charts_path = local_charts
        elif local_paper.exists():
            charts_path = local_paper
            cfg.setdefault("chart_style", "paper")
        else:
            charts_path = local_charts

    chart_style = str(cfg.get("chart_style", "mplfinance")).strip().lower()
    if chart_style not in {"mplfinance", "paper"}:
        raise ValueError(f"Unknown chart_style={chart_style!r} in {base / 'project.json'}")

    return MLChartProject(
        name=project_name,
        project_dir=base,
        charts_dir=charts_path,
        models_dir=base / "models",
        raw_data_dir=Path(AppFolderPath.mlChart.rawData),
        processed_x=base / "processedX.npy",
        processed_y=base / "processedY.npy",
        chart_style=chart_style,
        lookback_days=int(cfg.get("lookback_days", 5)),
        future_days=int(cfg.get("future_days", 5)),
        config=cfg,
    )


def write_project_json(project_dir: Path, config: dict) -> Path:
    project_dir.mkdir(parents=True, exist_ok=True)
    path = project_dir / "project.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")
    return path
