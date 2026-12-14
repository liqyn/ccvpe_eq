"""Position and angle error summaries."""

import numpy as np


def metrics(err):
    err = np.asarray(err)
    out = {"n": int(len(err)), "mean": float(err.mean()), "median": float(np.median(err))}
    out.update({f"<{k}m": float((err < k).mean()) for k in (5, 10, 25, 50, 100)})
    return out


def angle_stats(err):
    err = np.asarray(err)
    return {
        "median": float(np.median(err)),
        "mean": float(err.mean()),
        "<5deg": float((err < 5).mean()),
        "<10deg": float((err < 10).mean()),
    }


def ang_diff(a, b):
    """Absolute circular difference in degrees."""
    d = abs(a - b) % 360
    return min(d, 360 - d)
