"""TensorRT fp16 engine for localize(); the map side stays in torch: python -m ccvpe_eq.deploy.trt <run.yaml>"""

import argparse
from pathlib import Path

import tensorrt as trt
import torch

from ..constants import SAT_PX
from ..models import from_config
from ..params import RunConfig
from ..train import load_weights

IN = ["grd", "sd"] + [f"s{i}" for i in range(5)]
OUT = ["logits"] + [f"sc{i}" for i in range(6)]


class _Localize(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, grd, sd, *skips):
        out = self.net.localize(grd, sd, list(skips))
        return (out[0], *out[3:])


def build(net, grd_hw, onnx_path, engine_path, max_batch=4):
    """Export net.localize to ONNX and build an fp16 engine; normalization and matching stay fp32 (fp16 overflows)."""
    net.eval()
    net.freeze_kernels()
    with torch.no_grad():
        sd, skips = net.encode_map(torch.zeros(1, 3, SAT_PX, SAT_PX, device="cuda"))
        ins = (torch.zeros(1, 3, *grd_hw, device="cuda"), sd, *skips)
        torch.onnx.export(
            _Localize(net),
            ins,
            str(onnx_path),
            input_names=IN,
            output_names=OUT,
            opset_version=17,
            dynamic_axes={n: {0: "b"} for n in IN + OUT},
        )
    log = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(log)
    nw = b.create_network(0)
    p = trt.OnnxParser(nw, log)
    assert p.parse(Path(onnx_path).read_bytes()), [p.get_error(i) for i in range(p.num_errors)]
    c = b.create_builder_config()
    c.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    c.set_flag(trt.BuilderFlag.FP16)
    c.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    E = trt.ElementWiseOperation
    for i in range(nw.num_layers):
        L = nw.get_layer(i)
        if L.type == trt.LayerType.ELEMENTWISE:
            L.__class__ = trt.IElementWiseLayer
        if L.type in (
            trt.LayerType.REDUCE,
            trt.LayerType.UNARY,
            trt.LayerType.EINSUM,
            trt.LayerType.MATRIX_MULTIPLY,
        ) or (L.type == trt.LayerType.ELEMENTWISE and L.op in (E.POW, E.DIV, E.MAX)):
            L.precision = trt.float32
            for j in range(L.num_outputs):
                L.set_output_type(j, trt.float32)
    prof = b.create_optimization_profile()
    for n, x in zip(IN, ins):
        prof.set_shape(n, (1, *x.shape[1:]), (1, *x.shape[1:]), (max_batch, *x.shape[1:]))
    c.add_optimization_profile(prof)
    Path(engine_path).write_bytes(b.build_serialized_network(nw, c))


class TRTLocalizer:
    """Drop-in for the model in evaluate(): map encoded by the torch net, localize() run by the engine."""

    def __init__(self, net, engine_path):
        self.net = net.eval()
        self.eng = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(Path(engine_path).read_bytes())
        self.ctx = self.eng.create_execution_context()

    def eval(self):
        return self

    def encode_map(self, sat):
        return self.net.encode_map(sat)

    def localize(self, grd, sd, skips):
        keep = [x.float().contiguous() for x in (grd, sd, *skips)]
        for n, x in zip(IN, keep):
            self.ctx.set_input_shape(n, tuple(x.shape))
            self.ctx.set_tensor_address(n, x.data_ptr())
        res = []
        for n in OUT:
            y = torch.empty(tuple(self.ctx.get_tensor_shape(n)), device="cuda")
            self.ctx.set_tensor_address(n, y.data_ptr())
            res.append(y)
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.current_stream().synchronize()
        return (res[0], None, None, *res[1:])

    def __call__(self, grd, sat):
        return self.localize(grd, *self.encode_map(sat))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    rc = RunConfig.load(p.parse_args().config)
    out = Path(rc.train.out_dir)
    net, grd_hw = from_config(rc.model, imagenet=False)
    load_weights(net, out / "best.pt")
    build(net.cuda(), grd_hw, out / "localize.onnx", out / "localize_fp16.engine")
    print(out / "localize_fp16.engine", flush=True)


if __name__ == "__main__":
    main()
