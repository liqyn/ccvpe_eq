"""Localize five Lunar X-view test panoramas with a released model and plot the results: python -m ccvpe_eq.demo"""

import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from .constants import SAT_PX
from .evaluation import ang_diff, roll_readout
from .models import from_config
from .params import ModelConfig, from_dict
from .train import load_weights

URL = "https://github.com/liqyn/ccvpe_eq/releases/download/v1.0"
REPO = Path(__file__).resolve().parents[1]
ZOOM_M = 160.0  # width of the close-up
DEMO_SHA256 = "1f11681d6ea8cb008e48894874ad674b10f400b9fef2bfe6de81376731d66767"


def fetch(name, sha256, cache):
    """Download a release asset into the cache once and check its hash."""
    path = cache / name
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        print(f"downloading {URL}/{name}", flush=True)
        urllib.request.urlretrieve(f"{URL}/{name}", path.with_suffix(".part"))
        path.with_suffix(".part").rename(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == sha256, f"{path}: sha256 {digest}, expected {sha256}"
    return path


def released_sha256(name):
    for line in (REPO / "weights.sha256").read_text().splitlines():
        sha, file = line.split()
        if file == name:
            return sha
    raise KeyError(f"{name} is not listed in weights.sha256")


def to_tensor(img, norm):
    x = torch.from_numpy(np.asarray(img, np.float32) / 255.0)
    return ((x - norm[0]) / norm[1])[None, None].repeat(1, 3, 1, 1).cuda()


def gpu_ms(f, n=50):
    for _ in range(10):
        f()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        f()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


def arrow(ax, r, c, heading, length, color):
    """Heading in degrees counter-clockwise from the top of the tile."""
    t = np.deg2rad(heading)
    end = (c - length * np.sin(t), r - length * np.cos(t))
    ax.annotate("", end, (c, r), arrowprops={"arrowstyle": "->", "color": color, "lw": 2})


def plot(results, hw, mpp, title, out):
    """One row per sample: panorama as input, full tile, close-up around the true position."""
    zoom = ZOOM_M / mpp / 2
    fig, axes = plt.subplots(
        len(results), 3, figsize=(16, 2.6 * len(results)), gridspec_kw={"width_ratios": [hw[1] / hw[0], 1, 1]}
    )
    for (s, g, m, heat, r, c, heading, err), (ax_p, ax_m, ax_z) in zip(results, axes):
        ax_p.imshow(g, cmap="gray", aspect="auto")
        ax_p.set_title(f"panorama {s['id']} at an unknown heading (true {s['heading_deg']:.0f}°)", fontsize=10)
        ax_z.imshow(m, cmap="gray")
        ax_z.imshow(heat, cmap="magma", alpha=0.7 * heat / heat.max())
        ax_m.imshow(m, cmap="gray")
        for ax, length in ((ax_m, SAT_PX / 8), (ax_z, zoom / 2)):
            ax.plot(s["col"], s["row"], "o", ms=9, mfc="none", mec="lime", mew=2)
            ax.plot(c + 0.5, r + 0.5, "x", ms=9, color="red", mew=2)
            arrow(ax, s["row"], s["col"], s["heading_deg"], length, "lime")
            arrow(ax, r + 0.5, c + 0.5, heading, length, "red")
        ax_m.set_title("1.28 km map tile", fontsize=10)
        ax_z.set_xlim(s["col"] - zoom, s["col"] + zoom)
        ax_z.set_ylim(s["row"] + zoom, s["row"] - zoom)
        ax_z.set_title(
            f"{ZOOM_M:.0f} m close-up: error {err:.1f} m, {ang_diff(heading, s['heading_deg']):.1f}°", fontsize=10
        )
        for ax in (ax_p, ax_m, ax_z):
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    if plt.get_backend().lower() != "agg":  # opens a window when a display is available
        plt.show()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", default="full_320_rows", help="config name in ccvpe_eq/config/ (default: the released model)"
    )
    p.add_argument("--out", type=Path, default=Path("demo.png"))
    p.add_argument("--cache", type=Path, default=Path.home() / ".cache/ccvpe_eq")
    a = p.parse_args()

    cfg = next((REPO / "ccvpe_eq/config").rglob(f"{a.model}.yaml"))
    mc = from_dict(ModelConfig, yaml.safe_load(cfg.read_text()).get("model"))
    net, hw = from_config(mc, imagenet=False)
    load_weights(net, fetch(f"{a.model}.pt", released_sha256(f"{a.model}.pt"), a.cache))
    net = net.cuda().eval()
    net.freeze_kernels()

    demo = a.cache / "demo"
    if not demo.exists():
        with zipfile.ZipFile(fetch("demo.zip", DEMO_SHA256, a.cache)) as z:
            z.extractall(a.cache)
    meta = json.loads((demo / "samples.json").read_text())
    mpp = meta["tile_m"] / SAT_PX

    results, times = [], []
    for s in meta["samples"]:
        pano = Image.open(demo / f"pano_{s['id']}").convert("L").resize(hw[::-1], Image.BILINEAR)
        grd = torch.roll(to_tensor(pano, mc.norm), round(s["roll"] * hw[1]), dims=3)  # unknown heading: rotate the pano
        sat = to_tensor(Image.open(demo / f"tile_{s['id']}").convert("L"), mc.norm)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            sd, skips = net.encode_map(sat)
            logits, _, _, *scores = net.localize(grd, sd, skips)
            times.append((gpu_ms(lambda: net.encode_map(sat)), gpu_ms(lambda: net.localize(grd, sd, skips))))
        r, c = divmod(int(logits[0].argmax()), SAT_PX)
        heading = roll_readout([x[0] for x in scores], r, c, mc.readout_temp)
        err = float(np.hypot(r + 0.5 - s["row"], c + 0.5 - s["col"]) * mpp)
        heat = F.softmax(logits[0].float(), 0).view(SAT_PX, SAT_PX).cpu().numpy()
        results.append((s, grd[0, 0].cpu().numpy(), sat[0, 0].cpu().numpy(), heat, r, c, heading, err))
        print(
            f"{s['id']}: position error {err:.1f} m, heading error {ang_diff(heading, s['heading_deg']):.1f} deg",
            flush=True,
        )

    map_ms, loc_ms = np.median(times, 0)
    title = (
        f"{a.model}. Green: true position and heading. Red: estimate. Heatmap: predicted position.\n"
        f"{torch.cuda.get_device_name()}, PyTorch bf16, batch 1: map encoding {map_ms:.1f} ms per tile, "
        f"localization {loc_ms:.1f} ms per panorama"
    )
    plot(results, hw, mpp, title, a.out)
    print(f"map encoding {map_ms:.1f} ms per tile, localization {loc_ms:.1f} ms per panorama; wrote {a.out}")


if __name__ == "__main__":
    main()
