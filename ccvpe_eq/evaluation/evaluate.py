"""Position and heading error; the heading is read from the matching scores."""

import numpy as np
import torch
import torch.nn.functional as F

from ..constants import SAT_PX
from .metrics import ang_diff, angle_stats, metrics


def roll_readout(scores, r, c, temp):
    """Heading (deg) from the matching scores at pixel (r, c): circular soft-argmax over bins, summed over levels."""
    z = 0
    for s in scores:
        nb, h = s.shape[0], s.shape[-1]
        p = F.softmax(s[:, int(r * h / SAT_PX), int(c * h / SAT_PX)].float() / temp, 0)
        z = z + (p * torch.exp(1j * torch.arange(nb, device=p.device) * 2 * np.pi / nb)).sum()
    return float(-np.degrees(np.angle(z.item())) % 360)  # bin j <-> heading -j * 360/nb


@torch.no_grad()
def evaluate(model, loader, tile_m, readout_temp, max_batches=None):
    model.eval()
    mpp = tile_m / SAT_PX
    yy, xx = torch.meshgrid(torch.arange(SAT_PX) + 0.5, torch.arange(SAT_PX) + 0.5, indexing="ij")
    errs, base, rows, yerr, mass25, logd = [], [], [], [], [], []
    for i, b in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        grd, sat = b["grd"].cuda(), b["sat"].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(grd, sat)
        logits = out[0].float()
        idx = logits.argmax(1).cpu()
        pr, pc = idx // SAT_PX, idx % SAT_PX
        e = (torch.stack([pr, pc], 1).float().add(0.5) * mpp - b["cam"]).norm(dim=1)
        lp = F.log_softmax(logits, 1).cpu().view(-1, SAT_PX, SAT_PX)
        for j in range(len(e)):
            cr, cc = (b["cam"][j] / mpp).tolist()
            mass25.append(float(lp[j][((yy - cr) ** 2 + (xx - cc) ** 2).sqrt() * mpp < 25].exp().sum()))
            logd.append(float(lp[j, min(int(cr), SAT_PX - 1), min(int(cc), SAT_PX - 1)]) - 2 * np.log(mpp))
            row = {
                "id": b["id"][j],
                "err": float(e[j]),
                "yaw_err": ang_diff(
                    roll_readout([s_[j] for s_ in out[3:]], int(pr[j]), int(pc[j]), readout_temp),
                    b["ang_deg"][j].item(),
                ),
            }
            yerr.append(row["yaw_err"])
            rows.append(row)
        errs += e.tolist()
        base += (b["cam"] - tile_m / 2).norm(dim=1).tolist()
    pe = np.asarray(errs)
    m = metrics(pe)
    m["centre_guess"] = metrics(base)
    m["heatmap"] = {
        "mass_within_25m_mean": float(np.mean(mass25)),
        "log_density_at_gt_per_m2_median": float(np.median(logd)),
    }
    ye = np.asarray(yerr)
    m["yaw_err"] = angle_stats(ye)
    for t in (5, 10, 25):
        k = pe < t
        m["yaw_err"][f"pos<{t}m"] = {
            "frac": float(k.mean()),
            "mean": float(ye[k].mean()) if k.any() else None,
            "median": float(np.median(ye[k])) if k.any() else None,
        }
    return m, rows
