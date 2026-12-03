"""Shared loading for the vein checks: the same leaflets as ``evaluate.py`` (seed 0)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from leafgen.paths import DATA

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SUBSETS = ("chamber", "field", "BILs", "tomato_entire", "tomato_asymmetry")
# (space, binary) -> label used in the tables
SPACES = {
    ("stats", False): "16 stats",
    ("stats", True): "11 stats (order-free)",
    ("botany", False): "botanical",
    ("botany_minor", False): "botanical + minor",
    ("botany", True): "VLA",
    ("dinov2", False): "DINOv2 grey",
    ("dinov2", True): "DINOv2 binary",
}


def load(subset: str):
    """held-out and training rasters, the 500 held-out leaflets of the tables (``pick``) and the
    500 training leaflets of ``ideal`` (``some``), drawn exactly as ``evaluate.py`` does."""
    folder = DATA / f"sam3_{subset}_veins"
    keys = ("instance_id", "veins", "masks")
    with np.load(folder / "raster256_split75.npz") as f:
        train = {k: f[k] for k in keys}
    with np.load(folder / "raster256_split75_holdout.npz") as f:
        held = {k: f[k] for k in keys}
    rng = np.random.default_rng(0)
    pick = np.sort(rng.permutation(len(held["instance_id"]))[:500])
    some = np.sort(rng.permutation(len(train["instance_id"]))[: len(pick)])
    return train, held, pick, some


def veinflow(subset: str, ids: np.ndarray) -> np.ndarray:
    g = np.load(DATA / "drawings" / f"veinflow_{subset}.npz")
    row = {k: i for i, k in enumerate(g["instance_id"])}
    return g["veins"][[row[k] for k in ids]]


def photo(ids: np.ndarray) -> np.ndarray:
    """photo id of each leaflet id (``<split>__<hash>__<n>__<photo>__ann_<k>``)."""
    return np.array([i.split("__")[3] for i in ids])


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def done(path: Path, keys: tuple) -> set:
    if not path.exists():
        return set()
    return {tuple(json.loads(line).get(k) for k in keys) for line in path.read_text().splitlines()}
