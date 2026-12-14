"""Evaluate trained runs under a set of scenarios: python -m ccvpe_eq.eval <eval.yaml>"""

import argparse
import dataclasses
import json
from pathlib import Path

from torch.utils.data import DataLoader

from .data import make_dataset, xview
from .evaluation import evaluate
from .models import from_config
from .params import EvalConfig, RunConfig, save_yaml
from .train import load_weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    cfg_path = p.parse_args().config
    ec = EvalConfig.load(cfg_path)
    for path in ec.runs:
        rc = RunConfig.load(cfg_path.parent / path)
        run = Path(rc.train.out_dir)
        net, grd_hw = from_config(rc.model, imagenet=False)
        net = net.cuda()
        load_weights(net, run / ec.weights)
        net.eval()
        net.freeze_kernels()
        m, bnd = xview.load_map(rc.data.root)
        _, va, te = xview.split(xview.load_labels(rc.data.root), bnd, rc.data)
        for name, sc in ec.scenarios.items():
            dc = dataclasses.replace(rc.data, tile_m=sc.tile_m or rc.data.tile_m)
            ds = make_dataset(
                dc,
                rc.model,
                te if sc.part == "test" else va,
                m,
                bnd,
                grd_hw,
                seed=0,
                rot_eval=sc.rot,
                aug_photo=sc.photo,
                aug_res=sc.res,
                ranges=ec.aug,
            )
            res, rows = evaluate(
                net,
                DataLoader(ds, batch_size=ec.batch_size, num_workers=ec.workers),
                dc.tile_m,
                rc.model.readout_temp,
                sc.max_batches,
            )
            out = run / f"eval_{name}"
            out.mkdir(exist_ok=True)
            save_yaml(
                dataclasses.replace(ec, runs=[str(cfg_path.parent / path)], scenarios={name: sc}), out / "config.yaml"
            )
            (out / "eval.json").write_text(json.dumps(res, indent=2))
            (out / "per_sample.json").write_text(json.dumps(rows))
            print(f"{out}: median {res['median']:.2f} m, <10m {res['<10m']:.3f}", flush=True)


if __name__ == "__main__":
    main()
