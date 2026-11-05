#!/usr/bin/env python3
"""
Scan processed charts for breaking points: setups before a major move within the horizon.

A breaking point matches when peak_abs = max(|day1|, ..., |dayH|) is within the threshold range.

Usage:
    python app/scripts/find_breaking_points.py --project basic5D-5 --threshold 5
    python app/scripts/find_breaking_points.py --project basic5D-5 --threshold 10 --max-threshold 40
    python app/scripts/find_breaking_points.py --project basic5D-5 --threshold 5 --direction up --top-visual 24
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

SCRIPT_PATH = Path(__file__).resolve()
APP_DIR = SCRIPT_PATH.parents[1]
REPO_ROOT = APP_DIR.parent

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from commonPyLib.helpers.file import AppFolderPath  # noqa: E402
from src.mlResolver.processedShards import (  # noqa: E402
    has_processed_data,
    load_concat_meta,
    load_processed_change,
    load_processed_x,
    processed_files_dir,
    discover_shards,
)


@dataclass
class BreakingPointMatch:
    index: int
    name: str
    ticker: str
    as_of_date: str
    peak_abs_pct: float
    peak_day: int  # 1-based day index within horizon
    peak_signed_pct: float
    direction: str
    change_vector: List[float]


def parse_chart_name(name: str) -> Tuple[str, str]:
    """Parse ticker and as-of date from V2 chart name when possible."""
    parts = name.split("_")
    ticker = parts[0] if parts else name
    as_of = parts[2] if len(parts) >= 3 else ""
    return ticker, as_of


def resolve_project_paths(
    project: Optional[str],
    x_file: Optional[str],
    change_file: Optional[str],
    meta_file: Optional[str],
    delay: int,
) -> Tuple[Path, Path, Optional[Path], Optional[Path]]:
    """
    Returns (x_path, change_path, meta_path, project_dir).
    project_dir is set when resolving via --project so callers can load shards.
    """
    if x_file and change_file:
        return (
            Path(x_file),
            Path(change_file),
            Path(meta_file) if meta_file else None,
            None,
        )

    if not project:
        raise ValueError("Provide --project or both --x-file and --change-file")

    (
        project_folder_path,
        _,
        _,
        _,
        processed_x_file,
        _,
    ) = AppFolderPath.getMLChartProjectFolderPath(project)
    project_path = Path(project_folder_path)
    if delay > 0:
        x_path = project_path / "processedX.npy"
        c_path = project_path / f"processedChange-delay{delay}.npy"
        m_path = project_path / f"processedMeta-delay{delay}.json"
    else:
        x_path = Path(processed_x_file)
        c_path = project_path / "processedChange.npy"
        m_path = project_path / "processedMeta.json"
    return x_path, c_path, m_path, project_path


def load_names(meta_path: Optional[Path], x_path: Path, count: int) -> List[str]:
    if meta_path and meta_path.is_file():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if isinstance(meta, list) and len(meta) >= count:
            names: List[str] = []
            for i in range(count):
                entry = meta[i]
                if isinstance(entry, dict) and entry.get("fileName"):
                    names.append(str(entry["fileName"]))
                else:
                    names.append(f"index_{i}")
            return names

    # Fallback: read names from processedX (slower)
    x_raw = np.load(x_path, allow_pickle=True)
    names = []
    for i in range(min(count, len(x_raw))):
        item = x_raw[i]
        if isinstance(item, (list, np.ndarray)) and len(item) >= 1:
            names.append(str(item[0]))
        else:
            names.append(f"index_{i}")
    while len(names) < count:
        names.append(f"index_{len(names)}")
    return names


def analyze_change_row(row: np.ndarray) -> Tuple[float, int, float]:
    """Return peak_abs_pct, peak_day (1-based), peak_signed_pct."""
    arr = np.asarray(row, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0, 0, 0.0
    abs_vals = np.abs(arr)
    peak_idx = int(np.argmax(abs_vals))
    peak_signed = float(arr[peak_idx])
    return float(abs_vals[peak_idx]), peak_idx + 1, peak_signed


def _pct_tag(value: float) -> str:
    return str(value).replace(".", "p")


def threshold_range_label(min_pct: float, max_pct: Optional[float]) -> str:
    if max_pct is not None:
        return f"{min_pct:g}%–{max_pct:g}%"
    return f">= {min_pct:g}%"


def scan_breaking_points(
    changes: np.ndarray,
    names: List[str],
    threshold_pct: float,
    direction: str,
    max_threshold_pct: Optional[float] = None,
) -> List[BreakingPointMatch]:
    n = len(changes)
    if len(names) < n:
        names = names + [f"index_{i}" for i in range(len(names), n)]

    matches: List[BreakingPointMatch] = []
    direction = direction.lower()

    for i in range(n):
        row = changes[i]
        peak_abs, peak_day, peak_signed = analyze_change_row(row)
        if peak_abs < threshold_pct:
            continue
        if max_threshold_pct is not None and peak_abs > max_threshold_pct:
            continue

        move_dir = "up" if peak_signed > 0 else "down" if peak_signed < 0 else "neutral"
        if direction == "up" and move_dir != "up":
            continue
        if direction == "down" and move_dir != "down":
            continue

        name = names[i]
        ticker, as_of = parse_chart_name(name)
        vec = row.astype(float).tolist() if isinstance(row, np.ndarray) else [float(v) for v in list(row)]
        matches.append(
            BreakingPointMatch(
                index=i,
                name=name,
                ticker=ticker,
                as_of_date=as_of,
                peak_abs_pct=peak_abs,
                peak_day=peak_day,
                peak_signed_pct=peak_signed,
                direction=move_dir,
                change_vector=vec,
            )
        )

    matches.sort(key=lambda m: m.peak_abs_pct, reverse=True)
    return matches


def write_csv(matches: List[BreakingPointMatch], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "index",
            "name",
            "ticker",
            "asOfDate",
            "peakAbsPct",
            "peakDay",
            "peakSignedPct",
            "direction",
            "changeVector",
        ])
        for m in matches:
            writer.writerow([
                m.index,
                m.name,
                m.ticker,
                m.as_of_date,
                f"{m.peak_abs_pct:.4f}",
                m.peak_day,
                f"{m.peak_signed_pct:.4f}",
                m.direction,
                ";".join(f"{v:.4f}" for v in m.change_vector),
            ])


def _matrix_to_2d(matrix: Any) -> Optional[np.ndarray]:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        return None
    return arr


def load_preview_matrices(
    x_path: Path,
    indices: List[int],
    x_raw: Optional[np.ndarray] = None,
) -> dict[int, np.ndarray]:
    """Load chart preview matrices for specific indices (single processedX read)."""
    if not indices:
        return {}
    if x_raw is None:
        x_raw = np.load(x_path, allow_pickle=True)
    previews: dict[int, np.ndarray] = {}
    for idx in indices:
        if idx < 0 or idx >= len(x_raw):
            continue
        item = x_raw[idx]
        if isinstance(item, (list, np.ndarray)) and len(item) >= 2:
            matrix = _matrix_to_2d(item[1])
        else:
            matrix = _matrix_to_2d(item)
        if matrix is not None:
            previews[idx] = matrix
    return previews


def render_visual_grid(
    matches: List[BreakingPointMatch],
    x_path: Path,
    out_path: Path,
    top_k: int,
    project: str,
    threshold_label: str,
    x_raw: Optional[np.ndarray] = None,
) -> None:
    if not matches or top_k <= 0:
        return

    top = matches[:top_k]
    indices = [m.index for m in top]
    previews = load_preview_matrices(x_path, indices, x_raw=x_raw)

    cols = min(4, top_k)
    rows = (len(top) + cols - 1) // cols

    fig = plt.figure(figsize=(3.2 * cols, 3.0 * rows), facecolor="#0b1220")
    gs = GridSpec(rows, cols, figure=fig, hspace=0.45, wspace=0.25)

    for i, match in enumerate(top):
        ax = fig.add_subplot(gs[i // cols, i % cols])
        matrix = previews.get(match.index)
        if matrix is None:
            ax.text(0.5, 0.5, "No preview", ha="center", va="center", color="#e2e8f0")
            ax.set_xticks([])
            ax.set_yticks([])
            continue

        ax.imshow(matrix, cmap="gray", vmin=0, vmax=255, interpolation="nearest", aspect="auto")
        title_name = match.name if len(match.name) <= 36 else match.name[:34] + "..."
        ax.set_title(
            f"#{i + 1}  {match.direction.upper()}  peak={match.peak_signed_pct:+.2f}% (day {match.peak_day})\n{title_name}",
            color="#e2e8f0",
            fontsize=7,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#334155")

    fig.suptitle(
        f"Breaking points · {project} · peak move {threshold_label} within horizon\n"
        f"Top {len(top)} by absolute peak move",
        color="#f8fafc",
        fontsize=11,
        y=0.995,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Find breaking-point charts from processedChange.")
    parser.add_argument("--project", type=str, default="basic5D-5", help="Project name under devProject/")
    parser.add_argument("--threshold", type=float, required=True, help="Min absolute %% move within horizon")
    parser.add_argument(
        "--max-threshold",
        type=float,
        default=None,
        help="Optional max absolute %% move within horizon (inclusive upper bound)",
    )
    parser.add_argument(
        "--direction",
        type=str,
        default="both",
        choices=["both", "up", "down"],
        help="Filter by direction of the peak move",
    )
    parser.add_argument("--x-file", type=str, default=None, help="Override processedX path")
    parser.add_argument("--change-file", type=str, default=None, help="Override processedChange path")
    parser.add_argument("--meta-file", type=str, default=None, help="Override processedMeta path")
    parser.add_argument("--delay", type=int, default=0, help="Use processedChange-delayN files")
    parser.add_argument("--top-visual", type=int, default=24, help="Number of top matches to render in PNG")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: app/files/temp)",
    )
    args = parser.parse_args()

    if args.max_threshold is not None and args.max_threshold < args.threshold:
        raise SystemExit(
            f"--max-threshold ({args.max_threshold}) must be >= --threshold ({args.threshold})"
        )

    x_path, change_path, meta_path, project_dir = resolve_project_paths(
        args.project,
        args.x_file,
        args.change_file,
        args.meta_file,
        args.delay,
    )

    use_shards = (
        project_dir is not None
        and args.delay == 0
        and not args.x_file
        and not args.change_file
        and has_processed_data(project_dir)
        and discover_shards(processed_files_dir(project_dir))
    )
    x_raw: Optional[np.ndarray] = None

    if use_shards:
        changes = load_processed_change(project_dir=project_dir)
        x_raw = load_processed_x(project_dir=project_dir)
        total = len(changes)
        print(f"Scanning {total:,} charts from processedFiles shards")
        names_meta = load_concat_meta(processed_files_dir(project_dir))
        names = []
        for i in range(total):
            if i < len(names_meta) and names_meta[i].get("fileName"):
                names.append(str(names_meta[i]["fileName"]))
            elif i < len(x_raw) and isinstance(x_raw[i], (list, np.ndarray)) and len(x_raw[i]) >= 1:
                names.append(str(x_raw[i][0]))
            else:
                names.append(f"index_{i}")
    else:
        if not x_path.is_file():
            raise SystemExit(f"processedX not found: {x_path}")
        if not change_path.is_file():
            raise SystemExit(f"processedChange not found: {change_path}")
        changes = np.load(change_path, allow_pickle=True)
        total = len(changes)
        print(f"Scanning {total:,} charts from {change_path.name}")
        names = load_names(meta_path, x_path, total)

    range_label = threshold_range_label(args.threshold, args.max_threshold)
    print(f"Peak move range: {range_label} absolute move within horizon")
    print(f"Direction filter: {args.direction}")
    matches = scan_breaking_points(
        changes, names, args.threshold, args.direction, args.max_threshold
    )

    up_count = sum(1 for m in matches if m.direction == "up")
    down_count = sum(1 for m in matches if m.direction == "down")
    neutral_count = len(matches) - up_count - down_count

    print()
    print(f"Total scanned: {total:,}")
    print(f"Matches: {len(matches):,} ({100.0 * len(matches) / total:.2f}%)")
    print(f"  Up: {up_count:,}  Down: {down_count:,}  Neutral: {neutral_count:,}")

    if matches:
        print()
        print("Top 10 by peak move:")
        for i, m in enumerate(matches[:10], start=1):
            print(
                f"  {i:2d}. {m.peak_signed_pct:+7.2f}% (day {m.peak_day})  "
                f"{m.ticker:8s}  {m.as_of_date}  {m.name}"
            )

    out_dir = Path(args.output_dir) if args.output_dir else APP_DIR / "files" / "temp"
    slug = args.project.replace("/", "_") if args.project else "custom"
    thresh_tag = _pct_tag(args.threshold)
    if args.max_threshold is not None:
        thresh_tag = f"{thresh_tag}-{_pct_tag(args.max_threshold)}"
    csv_path = out_dir / f"breaking_points_{slug}_t{thresh_tag}.csv"
    png_path = out_dir / f"breaking_points_{slug}_t{thresh_tag}.png"

    write_csv(matches, csv_path)
    print()
    print(f"CSV: {csv_path}")

    project_label = args.project or x_path.parent.name
    render_visual_grid(
        matches, x_path, png_path, args.top_visual, project_label, range_label, x_raw=x_raw
    )
    if matches and args.top_visual > 0:
        print(f"PNG: {png_path}")


if __name__ == "__main__":
    main()
