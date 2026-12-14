"""Per-panorama cost and runtime accuracy: python -m ccvpe_eq.benchmark <run.yaml>..."""

import argparse
import json
import time
from pathlib import Path

import onnxruntime as ort
import torch
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

from .constants import SAT_PX
from .data import make_dataset, xview
from .deploy.trt import IN, TRTLocalizer, build
from .evaluation import evaluate
from .models import from_config
from .params import RunConfig
from .train import load_weights

THREADS = 4


class ORTLocalizer:
    """Map side in torch on the GPU, localize() in ONNX Runtime on the CPU."""

    def __init__(self, net, sess):
        self.net, self.sess = net, sess

    def eval(self):
        return self

    def __call__(self, grd, sat):
        sd, skips = self.net.encode_map(sat)
        feed = {n: x.float().cpu().numpy() for n, x in zip(IN, (grd, sd, *skips))}
        out = [torch.from_numpy(y).cuda() for y in self.sess.run(None, feed)]
        return (out[0], None, None, *out[1:])


def ort_session(path):
    o = ort.SessionOptions()
    o.intra_op_num_threads = THREADS
    o.enable_mem_pattern = o.enable_mem_reuse = False  # memory reuse breaks a ReduceMax output shape
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def gpu_ms(f, n=100):
    for _ in range(20):
        f()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        f()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


def cpu_ms(f, n=20):
    for _ in range(3):
        f()
    t = time.perf_counter()
    for _ in range(n):
        f()
    return (time.perf_counter() - t) / n * 1e3


def accuracy(model, ds, rc):
    res, _ = evaluate(
        model, DataLoader(ds, batch_size=4, num_workers=6), rc.data.tile_m, rc.model.readout_temp
    )  # batch 4 = engine max
    return {k: res[k] for k in ("median", "<10m", "<25m", "<100m")}


def bench(cfg):
    rc = RunConfig.load(cfg)
    out = Path(rc.train.out_dir)
    net, hw = from_config(rc.model, imagenet=False)
    load_weights(net, out / "best.pt")
    net = net.cuda()
    onnx_p, eng_p = out / "localize.onnx", out / "localize_fp16.engine"
    build(net, hw, onnx_p, eng_p)
    trt_net = TRTLocalizer(net, eng_p)
    sess = ort_session(onnx_p)
    grd = torch.randn(1, 3, *hw, device="cuda")
    pano_side = [net.grd_efficientnet, net.up, net.cv] + [
        getattr(net, f"grd_feature_to_descriptor{i}") for i in range(1, 7)
    ]
    r = {"params_M": sum(p.numel() for m in pano_side for p in m.parameters()) / 1e6}
    with torch.no_grad():
        sd, skips = net.encode_map(torch.randn(1, 3, SAT_PX, SAT_PX, device="cuda"))
        with FlopCounterMode(display=False) as fc:
            net.localize(grd, sd, skips)
        r["GMACs"] = fc.get_total_flops() / 2e9
        r["gpu_trt_fp16_ms"] = gpu_ms(lambda: trt_net.localize(grd, sd, skips))
        feed = {n: x.float().cpu().numpy() for n, x in zip(IN, (grd, sd, *skips))}
        r["cpu_ort_fp32_ms"] = cpu_ms(lambda: sess.run(None, feed))
    m, bnd = xview.load_map(rc.data.root)
    _, _, te = xview.split(xview.load_labels(rc.data.root), bnd, rc.data)
    ds = make_dataset(rc.data, rc.model, te, m, bnd, hw, seed=0)
    r["trt_fp16"] = accuracy(trt_net, ds, rc)
    r["ort_fp32"] = accuracy(ORTLocalizer(net, sess), ds, rc)
    (out / "benchmark.json").write_text(json.dumps(r, indent=2))
    print(
        f"{out}: {r['GMACs']:.1f} GMACs, GPU {r['gpu_trt_fp16_ms']:.2f} ms, CPU {r['cpu_ort_fp32_ms']:.0f} ms",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("configs", type=Path, nargs="+")
    torch.set_num_threads(THREADS)
    for cfg in p.parse_args().configs:
        bench(cfg)


if __name__ == "__main__":
    main()
