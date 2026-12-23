"""
Paper-faithful OHLC image painter (Jiang–Kelly–Xiu, JF 2023).

Renders directly into a fixed binary pixel grid — no matplotlib / mplfinance.
Kept separate from createOneChart.py (Yahoo-style plot → resize pipeline).

Spec highlights:
  - width = 3 * lookback_days  (5→15, 20→60, 60→180)
  - height = 32 / 64 / 96
  - each day: open | high-low bar | close  (1 px each)
  - price pane = top 4/5, volume pane = bottom 1/5
  - lookback-length MA on center column, connected across days
  - black background (0), white ink (255)
"""

from __future__ import annotations

import os
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

IMAGE_HEIGHT = {5: 32, 20: 64, 60: 96}
COLS_PER_DAY = 3
WHITE = 255


def paper_image_size(lookback_days: int) -> Tuple[int, int]:
    if lookback_days not in IMAGE_HEIGHT:
        raise ValueError(f"lookback_days must be one of {sorted(IMAGE_HEIGHT)}, got {lookback_days}")
    h = IMAGE_HEIGHT[lookback_days]
    w = COLS_PER_DAY * lookback_days
    return h, w


def _price_panel_rows(height: int) -> int:
    return (height * 4) // 5


def _price_to_row(value: float, pmin: float, prange: float, price_rows: int) -> int:
    if not np.isfinite(value) or price_rows <= 0:
        return -1
    if prange <= 0:
        return price_rows // 2
    norm = (value - pmin) / prange
    norm = float(np.clip(norm, 0.0, 1.0))
    # row 0 = top of price pane (high prices)
    return int(round((1.0 - norm) * (price_rows - 1)))


def _draw_line(img: np.ndarray, r0: int, c0: int, r1: int, c1: int, value: int = WHITE) -> None:
    """Bresenham line on a 2D uint8 image."""
    h, w = img.shape
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc
    r, c = r0, c0
    while True:
        if 0 <= r < h and 0 <= c < w:
            img[r, c] = value
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc


def render_paper_ohlc_image(
    opens: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    volumes: Sequence[float],
    moving_averages: Optional[Sequence[float]] = None,
    lookback_days: Optional[int] = None,
) -> np.ndarray:
    """
    Build a paper-faithful uint8 image (H, W), values in {0, 255}.

    Arrays must be length lookback_days (or lookback_days inferred from len(closes)).
    Missing / non-finite OHLC days are left blank (paper: blank columns).
    """
    n = int(lookback_days if lookback_days is not None else len(closes))
    if n not in IMAGE_HEIGHT:
        raise ValueError(f"Unsupported lookback_days={n}")
    if not (len(opens) == len(highs) == len(lows) == len(closes) == len(volumes) == n):
        raise ValueError(
            f"OHLCV lengths must equal lookback_days={n}; "
            f"got o={len(opens)} h={len(highs)} l={len(lows)} c={len(closes)} v={len(volumes)}"
        )

    height, width = paper_image_size(n)
    price_rows = _price_panel_rows(height)
    vol_start = price_rows  # first volume row
    img = np.zeros((height, width), dtype=np.uint8)

    o = np.asarray(opens, dtype=float)
    h = np.asarray(highs, dtype=float)
    l = np.asarray(lows, dtype=float)
    c = np.asarray(closes, dtype=float)
    v = np.asarray(volumes, dtype=float)
    if moving_averages is None:
        ma = np.full(n, np.nan, dtype=float)
    else:
        if len(moving_averages) != n:
            raise ValueError(f"moving_averages length {len(moving_averages)} != {n}")
        ma = np.asarray(moving_averages, dtype=float)

    valid = np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
    if not np.any(valid):
        return img

    price_vals = np.concatenate([o[valid], h[valid], l[valid], c[valid]])
    ma_valid = ma[np.isfinite(ma)]
    if ma_valid.size:
        price_vals = np.concatenate([price_vals, ma_valid])
    pmin = float(np.min(price_vals))
    pmax = float(np.max(price_vals))
    prange = max(pmax - pmin, 1e-12)

    vol_pos = v[np.isfinite(v) & (v > 0)]
    vmax = float(np.max(vol_pos)) if vol_pos.size else 0.0

    ma_points: list[tuple[int, int]] = []  # (row, center_col)

    for day in range(n):
        col0 = day * COLS_PER_DAY
        open_col = col0
        bar_col = col0 + 1
        close_col = col0 + 2

        if valid[day]:
            open_row = _price_to_row(o[day], pmin, prange, price_rows)
            high_row = _price_to_row(h[day], pmin, prange, price_rows)
            low_row = _price_to_row(l[day], pmin, prange, price_rows)
            close_row = _price_to_row(c[day], pmin, prange, price_rows)
            top = min(high_row, low_row)
            bottom = max(high_row, low_row)
            img[top : bottom + 1, bar_col] = WHITE
            img[open_row, open_col] = WHITE
            img[close_row, close_col] = WHITE

            if np.isfinite(ma[day]):
                ma_row = _price_to_row(ma[day], pmin, prange, price_rows)
                if ma_row >= 0:
                    img[ma_row, bar_col] = WHITE
                    ma_points.append((ma_row, bar_col))

        if vmax > 0 and np.isfinite(v[day]) and v[day] > 0:
            vol_norm = float(np.clip(v[day] / vmax, 0.0, 1.0))
            vol_h = max(1, int(round(vol_norm * (height - vol_start))))
            end_row = height - 1
            start_row = max(vol_start, end_row - vol_h + 1)
            img[start_row : end_row + 1, open_col : close_col + 1] = WHITE

    # Connect MA center-column dots (paper: "a line is drawn by connecting those dots")
    for i in range(1, len(ma_points)):
        r0, c0 = ma_points[i - 1]
        r1, c1 = ma_points[i]
        _draw_line(img, r0, c0, r1, c1, WHITE)

    return img


def createOnePaperChart(
    opens: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    volumes: Sequence[float],
    movingAverages: Optional[Sequence[float]],
    lookbackDays: int,
    folderPath: str,
    fileName: str,
) -> str:
    """
    Render and save a paper-faithful chart PNG under folderPath/{fileName}.png.
    Returns the output path.
    """
    img = render_paper_ohlc_image(
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        volumes=volumes,
        moving_averages=movingAverages,
        lookback_days=lookbackDays,
    )
    os.makedirs(folderPath, exist_ok=True)
    out_path = os.path.join(folderPath, f"{fileName}.png")
    Image.fromarray(img, mode="L").save(out_path)
    return out_path


def save_paper_chart_matrix(
    img: np.ndarray,
    folder_path: str,
    file_name: str,
    also_png: bool = True,
) -> dict:
    """Save uint8 matrix as .npy (and optional .png) under folder_path."""
    os.makedirs(folder_path, exist_ok=True)
    npy_path = os.path.join(folder_path, f"{file_name}.npy")
    np.save(npy_path, img)
    result = {"npy": npy_path}
    if also_png:
        png_path = os.path.join(folder_path, f"{file_name}.png")
        Image.fromarray(img, mode="L").save(png_path)
        result["png"] = png_path
    return result


def compute_window_moving_average(closes: Sequence[float], window: int) -> np.ndarray:
    """
    Simple trailing MA of length `window` over `closes`.
    Returns array same length as closes; leading values that lack a full window are NaN.
    """
    c = np.asarray(closes, dtype=float)
    out = np.full(len(c), np.nan, dtype=float)
    if window <= 0 or len(c) < window:
        return out
    # cumsum trick
    cs = np.cumsum(np.where(np.isfinite(c), c, 0.0))
    valid = np.isfinite(c).astype(int)
    cv = np.cumsum(valid)
    for i in range(window - 1, len(c)):
        if cv[i] - (cv[i - window] if i >= window else 0) == window:
            total = cs[i] - (cs[i - window] if i >= window else 0.0)
            out[i] = total / window
    return out
