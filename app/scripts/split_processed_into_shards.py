#!/usr/bin/env python3
"""
Split legacy root processedX/Change/Meta into numbered shards under processedFiles/.

Example:
    python app/scripts/split_processed_into_shards.py --project basic5D-5
    python app/scripts/split_processed_into_shards.py --project basic5D-5 --max-entries 1000000 --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
APP_DIR = SCRIPT_PATH.parents[1]
REPO_ROOT = APP_DIR.parent

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from commonPyLib.helpers.file import AppFolderPath  # noqa: E402
from src.mlResolver.processedShards import (  # noqa: E402
    DEFAULT_MAX_ENTRIES_PER_SHARD,
    processed_files_dir,
    shard_paths,
    write_manifest,
    discover_shards,
    total_processed_count,
)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_base = str(path) + ".tmp"
    np.save(tmp_base, arr)
    written = tmp_base + ".npy" if not tmp_base.endswith(".npy") else tmp_base
    if not os.path.exists(written) and os.path.exists(tmp_base):
        written = tmp_base
    os.replace(written, path)


def _atomic_save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def split_project(
    project_name: str,
    max_entries: int,
    dry_run: bool,
    logger: logging.Logger,
) -> None:
    (
        project_folder_path,
        _,
        _,
        _,
        processed_x_file,
        _,
    ) = AppFolderPath.getMLChartProjectFolderPath(project_name)

    project = Path(project_folder_path)
    x_path = Path(processed_x_file)
    change_path = project / "processedChange.npy"
    meta_path = project / "processedMeta.json"
    out_dir = processed_files_dir(project)

    for p, label in ((x_path, "processedX"), (change_path, "processedChange"), (meta_path, "processedMeta")):
        if not p.is_file():
            raise SystemExit(f"Missing {label}: {p}")

    existing = discover_shards(out_dir)
    if existing:
        raise SystemExit(
            f"processedFiles already has shards {existing}. "
            "Refuse to overwrite. Move/remove them first if you intend to re-split."
        )

    logger.info("Loading %s ...", x_path)
    x_data = np.load(x_path, allow_pickle=True)
    logger.info("Loading %s ...", change_path)
    change_data = np.load(change_path, allow_pickle=True)
    logger.info("Loading %s ...", meta_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta_data = json.load(f)
    if not isinstance(meta_data, list):
        raise SystemExit(f"processedMeta must be a JSON list, got {type(meta_data)}")

    n = len(x_data)
    if len(change_data) != n or len(meta_data) != n:
        raise SystemExit(
            f"Count mismatch: X={len(x_data)} Change={len(change_data)} Meta={len(meta_data)}"
        )

    logger.info("Total rows: %s", f"{n:,}")
    logger.info("Max entries per shard: %s", f"{max_entries:,}")
    n_shards = (n + max_entries - 1) // max_entries if n else 0
    logger.info("Will create %d shard(s) under %s", n_shards, out_dir)

    if dry_run:
        for i in range(n_shards):
            start = i * max_entries
            end = min(start + max_entries, n)
            shard_n = i + 1
            logger.info("  shard %d: rows [%d, %d) -> %d entries", shard_n, start, end, end - start)
        logger.info("Dry run only; no files written.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    shard_nums: list[int] = []
    for i in range(n_shards):
        start = i * max_entries
        end = min(start + max_entries, n)
        shard_n = i + 1
        shard_nums.append(shard_n)
        x_out, c_out, m_out = shard_paths(out_dir, shard_n)
        logger.info("Writing shard %d (%s rows) ...", shard_n, f"{end - start:,}")
        _atomic_save_npy(x_out, np.array(x_data[start:end], dtype=object))
        _atomic_save_npy(c_out, np.array(change_data[start:end]))
        _atomic_save_json(m_out, meta_data[start:end])

    write_manifest(out_dir, shard_nums, max_entries)

    legacy_dir = out_dir / "legacy_root"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    for src in (x_path, change_path, meta_path):
        dest = legacy_dir / src.name
        if dest.exists():
            dest = legacy_dir / f"{src.stem}_migrated{src.suffix}"
        logger.info("Moving %s -> %s", src, dest)
        shutil.move(str(src), str(dest))

    total = total_processed_count(out_dir)
    logger.info("Done. Shards=%s total_count=%s", shard_nums, f"{total:,}")
    if total != n:
        raise SystemExit(f"Verification failed: expected {n}, got {total}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Split root processed files into 1M shards.")
    parser.add_argument("--project", default="basic5D-5")
    parser.add_argument(
        "--max-entries",
        type=int,
        default=DEFAULT_MAX_ENTRIES_PER_SHARD,
        help=f"Max rows per shard (default {DEFAULT_MAX_ENTRIES_PER_SHARD}).",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    split_project(args.project, args.max_entries, args.dry_run, logging.getLogger("split_shards"))


if __name__ == "__main__":
    main()
