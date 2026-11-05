"""
Numbered processed-file shards under <project>/processedFiles/.

Layout:
  processedFiles/processedX1.npy
  processedFiles/processedChange1.npy
  processedFiles/processedMeta1.json
  ...
  processedFiles/manifest.json

Writers append only into the active (last non-full) shard and spill into N+1
when a shard reaches max_entries_per_shard. Readers treat shards 1..N as one
virtual dataset.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_MAX_ENTRIES_PER_SHARD = 1_000_000
SHARD_X_RE = re.compile(r"^processedX(\d+)\.npy$")


def processed_files_dir(project_dir: str | Path) -> Path:
    return Path(project_dir) / "processedFiles"


def shard_paths(processed_dir: str | Path, n: int) -> Tuple[Path, Path, Path]:
    d = Path(processed_dir)
    return (
        d / f"processedX{n}.npy",
        d / f"processedChange{n}.npy",
        d / f"processedMeta{n}.json",
    )


def manifest_path(processed_dir: str | Path) -> Path:
    return Path(processed_dir) / "manifest.json"


def discover_shards(processed_dir: str | Path) -> List[int]:
    d = Path(processed_dir)
    if not d.is_dir():
        return []
    found: set[int] = set()
    for p in d.iterdir():
        if not p.is_file():
            continue
        m = SHARD_X_RE.match(p.name)
        if m:
            found.add(int(m.group(1)))
    return sorted(found)


def write_manifest(
    processed_dir: str | Path,
    shards: Sequence[int],
    max_entries_per_shard: int = DEFAULT_MAX_ENTRIES_PER_SHARD,
) -> None:
    d = Path(processed_dir)
    d.mkdir(parents=True, exist_ok=True)
    payload = {
        "max_entries_per_shard": int(max_entries_per_shard),
        "shards": [int(s) for s in shards],
    }
    path = manifest_path(d)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def read_manifest(processed_dir: str | Path) -> Dict[str, Any]:
    path = manifest_path(processed_dir)
    if not path.is_file():
        shards = discover_shards(processed_dir)
        return {
            "max_entries_per_shard": DEFAULT_MAX_ENTRIES_PER_SHARD,
            "shards": shards,
        }
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        return {
            "max_entries_per_shard": DEFAULT_MAX_ENTRIES_PER_SHARD,
            "shards": discover_shards(processed_dir),
        }
    shards = data.get("shards")
    if not isinstance(shards, list) or not shards:
        shards = discover_shards(processed_dir)
    max_entries = data.get("max_entries_per_shard", DEFAULT_MAX_ENTRIES_PER_SHARD)
    return {
        "max_entries_per_shard": int(max_entries),
        "shards": [int(s) for s in shards],
    }


def _count_meta(meta_path: Path) -> int:
    if not meta_path.is_file():
        return 0
    with open(meta_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return len(data) if isinstance(data, list) else 0


def shard_count(processed_dir: str | Path, n: int) -> int:
    _, _, meta = shard_paths(processed_dir, n)
    return _count_meta(meta)


def total_processed_count(processed_dir: str | Path) -> int:
    return sum(shard_count(processed_dir, n) for n in discover_shards(processed_dir))


def load_all_chart_names(processed_dir: str | Path) -> set[str]:
    """Load chart names from all processedMetaN.json files (no matrices)."""
    names: set[str] = set()
    for n in discover_shards(processed_dir):
        _, _, meta_path = shard_paths(processed_dir, n)
        if not meta_path.is_file():
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                continue
            for entry in data:
                if isinstance(entry, dict):
                    name = entry.get("fileName")
                    if isinstance(name, str) and name.strip():
                        names.add(name.strip())
        except Exception:
            continue
    return names


def active_shard_info(
    processed_dir: str | Path,
    max_entries_per_shard: int = DEFAULT_MAX_ENTRIES_PER_SHARD,
) -> Tuple[int, int]:
    """
    Return (shard_number, current_count) for the shard that should receive new rows.
    If none exist, returns (1, 0). If the last shard is full, returns (last+1, 0).
    """
    shards = discover_shards(processed_dir)
    if not shards:
        return 1, 0
    last = shards[-1]
    count = shard_count(processed_dir, last)
    if count >= max_entries_per_shard:
        return last + 1, 0
    return last, count


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp.npy"
    # np.save appends .npy if missing; use explicit path without double suffix
    tmp_base = str(path) + ".tmp"
    np.save(tmp_base, arr)
    # np.save may write tmp_base.npy
    written = tmp_base + ".npy" if not tmp_base.endswith(".npy") else tmp_base
    if not os.path.exists(written) and os.path.exists(tmp_base):
        written = tmp_base
    os.replace(written, path)


def _atomic_save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _load_shard_arrays(
    x_path: Path, change_path: Path, meta_path: Path
) -> Tuple[List[Any], List[Any], List[Any]]:
    x_list: List[Any] = []
    change_list: List[Any] = []
    meta_list: List[Any] = []

    if x_path.is_file():
        x_data = np.load(x_path, allow_pickle=True)
        x_list = list(x_data)

    if change_path.is_file():
        c_data = np.load(change_path, allow_pickle=True)
        change_list = list(c_data)

    if meta_path.is_file():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if isinstance(meta, list):
            meta_list = meta

    return x_list, change_list, meta_list


def _write_shard(
    processed_dir: Path,
    n: int,
    x_list: List[Any],
    change_list: List[Any],
    meta_list: List[Any],
) -> None:
    x_path, change_path, meta_path = shard_paths(processed_dir, n)
    _atomic_save_npy(x_path, np.array(x_list, dtype=object))
    _atomic_save_npy(change_path, np.array(change_list))
    _atomic_save_json(meta_path, meta_list)


def append_to_shards(
    processed_dir: str | Path,
    new_x: Sequence[Any],
    new_change: Sequence[Any],
    new_meta: Sequence[Any],
    max_entries_per_shard: int = DEFAULT_MAX_ENTRIES_PER_SHARD,
) -> Dict[str, Any]:
    """
    Append new rows into the active shard, spilling into subsequent shards as needed.
    Only rewrites shards that receive new rows. Returns summary stats.
    """
    if not (len(new_x) == len(new_change) == len(new_meta)):
        raise ValueError(
            f"append lengths must match: x={len(new_x)} change={len(new_change)} meta={len(new_meta)}"
        )
    if len(new_x) == 0:
        return {"appended": 0, "shards_touched": [], "total": total_processed_count(processed_dir)}

    d = Path(processed_dir)
    d.mkdir(parents=True, exist_ok=True)

    shard_n, existing_count = active_shard_info(d, max_entries_per_shard)
    offset = 0
    touched: List[int] = []

    while offset < len(new_x):
        x_path, change_path, meta_path = shard_paths(d, shard_n)
        if existing_count > 0 and x_path.is_file():
            x_list, change_list, meta_list = _load_shard_arrays(x_path, change_path, meta_path)
            # Trust lists; re-sync length to shortest if mismatched
            n_exist = min(len(x_list), len(change_list), len(meta_list)) if meta_list else min(len(x_list), len(change_list))
            if meta_list:
                x_list, change_list, meta_list = x_list[:n_exist], change_list[:n_exist], meta_list[:n_exist]
            else:
                x_list, change_list = x_list[:n_exist], change_list[:n_exist]
                meta_list = [{"fileName": item[0], "source": "existing"} if isinstance(item, (list, np.ndarray)) and len(item) >= 1 else {"fileName": str(i), "source": "existing"} for i, item in enumerate(x_list)]
        else:
            x_list, change_list, meta_list = [], [], []

        room = max_entries_per_shard - len(x_list)
        if room <= 0:
            shard_n += 1
            existing_count = 0
            continue

        take = min(room, len(new_x) - offset)
        x_list.extend(new_x[offset : offset + take])
        change_list.extend(new_change[offset : offset + take])
        meta_list.extend(new_meta[offset : offset + take])
        _write_shard(d, shard_n, x_list, change_list, meta_list)
        touched.append(shard_n)

        offset += take
        if len(x_list) >= max_entries_per_shard:
            shard_n += 1
            existing_count = 0
        else:
            existing_count = len(x_list)

    all_shards = discover_shards(d)
    write_manifest(d, all_shards, max_entries_per_shard)
    return {
        "appended": len(new_x),
        "shards_touched": touched,
        "total": total_processed_count(d),
        "shards": all_shards,
    }


def resolve_processed_dir(
    project_dir: str | Path,
    *,
    prefer_shards: bool = True,
) -> Tuple[Optional[Path], str]:
    """
    Return (processed_dir_or_None, mode) where mode is 'shards' or 'legacy'.
    If shards exist, prefer them. Else fall back to legacy root files.
    """
    project = Path(project_dir)
    pdir = processed_files_dir(project)
    if prefer_shards and discover_shards(pdir):
        return pdir, "shards"
    legacy_x = project / "processedX.npy"
    if legacy_x.is_file():
        return None, "legacy"
    # Empty shards dir is still the target for new writes
    return pdir, "shards"


def load_concat_x(processed_dir: str | Path) -> np.ndarray:
    """Concatenate all processedXN.npy into one object array."""
    shards = discover_shards(processed_dir)
    if not shards:
        return np.array([], dtype=object)
    parts: List[np.ndarray] = []
    for n in shards:
        x_path, _, _ = shard_paths(processed_dir, n)
        if x_path.is_file():
            parts.append(np.load(x_path, allow_pickle=True))
    if not parts:
        return np.array([], dtype=object)
    if len(parts) == 1:
        return parts[0]
    return np.concatenate(parts, axis=0)


def load_concat_change(processed_dir: str | Path) -> np.ndarray:
    shards = discover_shards(processed_dir)
    if not shards:
        return np.array([])
    parts: List[np.ndarray] = []
    for n in shards:
        _, c_path, _ = shard_paths(processed_dir, n)
        if c_path.is_file():
            parts.append(np.load(c_path, allow_pickle=True))
    if not parts:
        return np.array([])
    if len(parts) == 1:
        return parts[0]
    return np.concatenate(parts, axis=0)


def load_concat_meta(processed_dir: str | Path) -> List[Dict[str, Any]]:
    shards = discover_shards(processed_dir)
    out: List[Dict[str, Any]] = []
    for n in shards:
        _, _, meta_path = shard_paths(processed_dir, n)
        if not meta_path.is_file():
            continue
        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            out.extend(e for e in data if isinstance(e, dict))
    return out


def iter_shard_xy(
    processed_dir: str | Path,
) -> Iterator[Tuple[int, np.ndarray, np.ndarray, List[Dict[str, Any]]]]:
    """Yield (shard_n, x_array, change_array, meta_list) for each shard."""
    for n in discover_shards(processed_dir):
        x_path, c_path, meta_path = shard_paths(processed_dir, n)
        x = np.load(x_path, allow_pickle=True) if x_path.is_file() else np.array([], dtype=object)
        c = np.load(c_path, allow_pickle=True) if c_path.is_file() else np.array([])
        meta: List[Dict[str, Any]] = []
        if meta_path.is_file():
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                meta = [e for e in data if isinstance(e, dict)]
        yield n, x, c, meta


def load_xy_for_project(
    project_dir: str | Path,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], str]:
    """
    Load X, change, meta for a project from shards if present, else legacy root files.
    Returns (x, change, meta, mode).
    """
    project = Path(project_dir)
    pdir, mode = resolve_processed_dir(project)
    if mode == "shards" and pdir is not None and discover_shards(pdir):
        return load_concat_x(pdir), load_concat_change(pdir), load_concat_meta(pdir), "shards"

    x_path = project / "processedX.npy"
    c_path = project / "processedChange.npy"
    m_path = project / "processedMeta.json"
    x = np.load(x_path, allow_pickle=True) if x_path.is_file() else np.array([], dtype=object)
    c = np.load(c_path, allow_pickle=True) if c_path.is_file() else np.array([])
    meta: List[Dict[str, Any]] = []
    if m_path.is_file():
        with open(m_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            meta = [e for e in data if isinstance(e, dict)]
    return x, c, meta, "legacy"


def load_processed_x(
    project_dir: str | Path | None = None,
    x_file: str | Path | None = None,
) -> np.ndarray:
    """Load processedX from an explicit file, else shards, else legacy root."""
    if x_file is not None:
        path = Path(x_file)
        if path.is_file():
            return np.load(path, allow_pickle=True)
    if project_dir is None:
        raise FileNotFoundError("No processedX file or project_dir provided")
    project = Path(project_dir)
    pdir = processed_files_dir(project)
    if discover_shards(pdir):
        return load_concat_x(pdir)
    legacy = project / "processedX.npy"
    if legacy.is_file():
        return np.load(legacy, allow_pickle=True)
    raise FileNotFoundError(f"processedX not found under {project}")


def load_processed_change(
    project_dir: str | Path | None = None,
    change_file: str | Path | None = None,
) -> np.ndarray:
    """Load processedChange from an explicit file, else shards, else legacy root."""
    if change_file is not None:
        path = Path(change_file)
        if path.is_file():
            return np.load(path, allow_pickle=True)
    if project_dir is None:
        raise FileNotFoundError("No processedChange file or project_dir provided")
    project = Path(project_dir)
    pdir = processed_files_dir(project)
    if discover_shards(pdir):
        return load_concat_change(pdir)
    legacy = project / "processedChange.npy"
    if legacy.is_file():
        return np.load(legacy, allow_pickle=True)
    raise FileNotFoundError(f"processedChange not found under {project}")


def has_processed_data(project_dir: str | Path) -> bool:
    project = Path(project_dir)
    if discover_shards(processed_files_dir(project)):
        return True
    return (project / "processedX.npy").is_file()


def default_paths_for_project(project_dir: str | Path) -> Dict[str, Any]:
    """
    Convenience for scripts: returns paths dict describing how to read/write.
    """
    project = Path(project_dir)
    pdir = processed_files_dir(project)
    shards = discover_shards(pdir)
    return {
        "project_dir": project,
        "processed_dir": pdir,
        "mode": "shards" if shards else ("shards" if not (project / "processedX.npy").is_file() else "legacy"),
        "shards": shards,
        "legacy_x": project / "processedX.npy",
        "legacy_change": project / "processedChange.npy",
        "legacy_meta": project / "processedMeta.json",
        "total_count": total_processed_count(pdir) if shards else (
            _count_meta(project / "processedMeta.json") if (project / "processedMeta.json").is_file() else 0
        ),
    }
