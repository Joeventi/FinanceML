"""
Create a paper-faithful ML chart project that reuses an existing paperCharts folder.

Example:
  python app/scripts/init_paper_project.py \\
      --name basic5D-5-paper \\
      --charts-dir app/files/mlChart/devProject/basic5D-5/paperCharts
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))

from commonPyLib.helpers.file import AppFolderPath  # noqa: E402
from commonPyLib.helpers.mlChartProject import resolve_ml_chart_project, write_project_json  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Initialize a paper-style ML chart project")
    p.add_argument("--name", default="basic5D-5-paper")
    p.add_argument(
        "--charts-dir",
        default="app/files/mlChart/devProject/basic5D-5/paperCharts",
        help="Path to paperCharts PNGs (absolute or repo-relative)",
    )
    p.add_argument("--lookback-days", type=int, default=5)
    p.add_argument("--future-days", type=int, default=5)
    args = p.parse_args()

    project_dir = Path(AppFolderPath.mlChart.devProject) / args.name
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "processedFiles").mkdir(exist_ok=True)
    (project_dir / "models").mkdir(exist_ok=True)
    (project_dir / "clusters").mkdir(exist_ok=True)

    charts = Path(args.charts_dir)
    if not charts.is_absolute():
        charts = (ROOT / charts).resolve()
    if not charts.is_dir():
        raise SystemExit(f"charts-dir not found: {charts}")

    # Store charts_dir relative to project when possible
    try:
        charts_rel = Path(os_path_relpath(charts, project_dir))
        charts_cfg: str | Path = charts_rel.as_posix()
    except Exception:
        charts_cfg = str(charts)

    cfg = {
        "name": args.name,
        "chart_style": "paper",
        "charts_dir": str(charts_cfg),
        "lookback_days": args.lookback_days,
        "future_days": args.future_days,
        "notes": (
            "Paper-faithful Jiang–Kelly–Xiu rasters. "
            "Transform skips LANCZOS resize; loads exact HxW binary charts."
        ),
    }
    path = write_project_json(project_dir, cfg)

    # README for humans
    readme = project_dir / "README.md"
    readme.write_text(
        "\n".join(
            [
                f"# {args.name}",
                "",
                "Paper-faithful chart project (`chart_style=paper`).",
                "",
                f"- Charts: `{charts}`",
                "- Processing uses hard binarize / no soft resize",
                "- Outputs land in `processedFiles/` under this project (separate from basic5D-5)",
                "",
                "Smoke test:",
                "",
                "```bash",
                f"python app/scripts/process_charts_updated.py --project {args.name} --max-items 200 --batch-size 100 --max-workers 8",
                "```",
                "",
                "Full / chunked:",
                "",
                "```bash",
                f"python app/scripts/process_charts_chunked.py --project {args.name} --chunk-size 50000 --max-workers 16",
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )

    resolved = resolve_ml_chart_project(args.name)
    print(json.dumps(
        {
            "project_json": str(path),
            "project_dir": str(resolved.project_dir),
            "charts_dir": str(resolved.charts_dir),
            "chart_style": resolved.chart_style,
            "charts_exist": resolved.charts_dir.is_dir(),
        },
        indent=2,
    ))


def os_path_relpath(path: Path, start: Path) -> str:
    import os

    return os.path.relpath(str(path), str(start))


if __name__ == "__main__":
    main()
