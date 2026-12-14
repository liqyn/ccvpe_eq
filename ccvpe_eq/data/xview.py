"""Lunar X-view labels, map and train/val/test splits."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def load_labels(root):
    with open(Path(root) / "train/labels.csv", encoding="utf-8-sig") as f:
        return [{"id": r["panorama_id"], "x": float(r["x"]), "y": float(r["y"])} for r in csv.DictReader(f)]


def load_map(root, part="train"):
    d = Path(root) / part / "map"
    meta = json.loads((d / f"{part}_map_metadata.json").read_text())
    r = meta["resolution_metres_per_pixel"]
    assert r["x"] == r["y"], f"non-square map pixels {r}"
    return np.asarray(Image.open(d / "map.png").convert("L")), {**meta["bounds_metres"], "mpp": float(r["x"])}


def block_split(rows, bounds, gap_m, grid, test_cells, val_cells=()):
    """Map blocks -> (train, val, test); test doubles as val without val cells. Drops train panos near held-out ones."""
    from scipy.spatial import cKDTree

    xy = np.array([[r["x"], r["y"]] for r in rows])
    nc, nr = grid
    bx = np.minimum(((xy[:, 0] - bounds["xmin"]) / (bounds["xmax"] - bounds["xmin"]) * nc).astype(int), nc - 1)
    by = np.minimum(((xy[:, 1] - bounds["ymin"]) / (bounds["ymax"] - bounds["ymin"]) * nr).astype(int), nr - 1)
    cid = by * nc + bx
    assert not set(val_cells) & set(test_cells), "val and test cells overlap"
    te, va = np.isin(cid, test_cells), np.isin(cid, val_cells)
    held = te | va
    tr = ~held & (cKDTree(xy[held]).query(xy)[0] > gap_m)

    def pick(mask):
        return [r for r, k in zip(rows, mask) if k]

    test = pick(te)
    return pick(tr), (pick(va) if len(val_cells) else test), test


def split(rows, bounds, dc):
    """(train, val, test); dc: DataConfig."""
    return block_split(rows, bounds, dc.gap_m, dc.block_grid, dc.block_test, dc.block_val)
