"""Train loop: Adam, optional cosine decay, per-epoch val; writes last.pt (resumable) and best.pt (val median)."""

import json
import time

import torch

from ..evaluation.evaluate import evaluate
from .loss import ccvpe_loss


def log_line(f, rec):
    print(json.dumps(rec), flush=True)
    f.write(json.dumps(rec) + "\n")
    f.flush()


def train(tc, net, train_dl, val_dl, out, tile_m, config, readout_temp):
    """tc: TrainConfig; config: saved in each checkpoint."""
    opt = torch.optim.Adam(net.parameters(), lr=tc.lr)
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, tc.epochs, eta_min=tc.lr * tc.lr_floor) if tc.cosine else None
    )
    start, best = 0, 1e9
    if (out / "last.pt").exists():
        r = torch.load(out / "last.pt", map_location="cuda")
        net.load_state_dict(r["model"])
        opt.load_state_dict(r["optim"])
        if sched:
            sched.load_state_dict(r["sched"])
        start, best = r["epoch"] + 1, r["best"]
        print(f"[resume] last.pt (epoch {r['epoch']}) loaded; resuming at epoch {start}", flush=True)
    with open(out / "log.jsonl", "a") as log:
        for ep in range(start, tc.epochs):
            net.train()
            t0 = time.time()
            for i, b in enumerate(train_dl):
                if tc.iters and i >= tc.iters:
                    break
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = net(b["grd"].cuda(), b["sat"].cuda())
                loss, ce, nce = ccvpe_loss(o, b, tc.w_nce, tc.w_ori)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if i % 100 == 0:
                    log_line(
                        log,
                        {
                            "ep": ep,
                            "it": i,
                            "loss": loss.item(),
                            "ce": ce,
                            "nce": nce,
                            "s/it": (time.time() - t0) / (i + 1),
                        },
                    )
            res = evaluate(net, val_dl, tile_m, readout_temp, tc.max_val_batches)[0] if val_dl else {}
            res["ep"], res["lr"] = ep, opt.param_groups[0]["lr"]
            if sched:
                sched.step()
            log_line(log, res)
            state = {"model": net.state_dict(), "epoch": ep, "config": config}
            if tc.save_every and (ep + 1) % tc.save_every == 0:
                (out / "checkpoints").mkdir(exist_ok=True)
                torch.save(state, out / f"checkpoints/epoch_{ep}.pt")
            if not val_dl or res["median"] < best:  # without val, best.pt is the latest epoch
                best = res.get("median", best)
                torch.save(state, out / "best.pt")
            torch.save(
                {**state, "best": best, "optim": opt.state_dict(), "sched": sched.state_dict() if sched else None},
                out / "last.pt",
            )
