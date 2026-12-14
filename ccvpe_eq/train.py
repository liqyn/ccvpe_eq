"""Train on Lunar X-view: python -m ccvpe_eq.train <config.yaml>; resumes from <out_dir>/last.pt."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import make_dataset, xview
from .models import from_config
from .params import RunConfig, save_yaml
from .training import train


def load_weights(net, path, drop=()):
    sd = {
        k: v
        for k, v in torch.load(path, map_location="cuda", weights_only=True)["model"].items()
        if not k.startswith(tuple(drop))
    }
    missing, unexpected = net.load_state_dict(sd, strict=not drop)
    assert not unexpected and all(k.startswith(tuple(drop)) for k in missing), (missing, unexpected)
    print(f"init {path}" + (f" (fresh: {', '.join(drop)})" if drop else ""), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    cfg = RunConfig.load(p.parse_args().config)
    dc, mc, tc = cfg.data, cfg.model, cfg.train
    out = Path(tc.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_yaml(cfg, out / "config.yaml")

    m, bnd = xview.load_map(dc.root)
    tr, va, te = xview.split(xview.load_labels(dc.root), bnd, dc)
    print(f"train {len(tr)} val {len(va)} test {len(te)} (gap {dc.gap_m:.0f} m)", flush=True)
    net, grd_hw = from_config(mc)
    net = net.cuda()
    if tc.init:
        load_weights(net, tc.init, tc.init_drop)

    def ds(rows, **kw):
        return make_dataset(dc, mc, rows, m, bnd, grd_hw, **kw)

    val_dl = DataLoader(ds(va, seed=0), batch_size=tc.batch_size, num_workers=tc.workers) if va else None
    train_dl = DataLoader(
        ds(
            tr,
            aug=tc.aug.rotate,
            aug_photo=tc.aug.photo,
            aug_res=tc.aug.res,
            aug_pano=tc.aug.pano,
            ranges=tc.aug.ranges,
        ),
        batch_size=tc.batch_size,
        shuffle=True,
        num_workers=tc.workers,
        drop_last=True,
    )
    train(tc, net, train_dl, val_dl, out, dc.tile_m, asdict(cfg), mc.readout_temp)


if __name__ == "__main__":
    main()
