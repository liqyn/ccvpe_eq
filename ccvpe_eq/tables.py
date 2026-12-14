"""Markdown result tables for the runs in an eval config: python -m ccvpe_eq.tables <eval.yaml>"""

import argparse
import json
from pathlib import Path

from .params import EvalConfig, RunConfig

MAIN = [("CCVPE-Eq", "full_320_rows"), ("CCVPE-Eq small", "quarter_decoder_320_rows")]
VARIANTS = [
    ("Full decoder, 320 rows (released)", "full_320_rows"),
    ("Full decoder, 320 rows, 20 more epochs", "full_320_rows_extra_epochs"),
    ("Full decoder, 256 rows", "full_256_rows"),
    ("Full decoder, 160 rows", "full_160_rows"),
    ("Half decoder, 320 rows", "half_decoder_320_rows"),
    ("Quarter decoder, 320 rows (small)", "quarter_decoder_320_rows"),
]
ABLATIONS = [
    ("Plain convolutions, 60 epochs", "plain_conv_60_epochs"),
    ("Plain convolutions, 100 epochs", "plain_conv_100_epochs"),
    ("No photometric, resolution or panorama augmentation", "no_aug"),
]


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def pct(x):
    return f"{100 * x:.1f}%"


def table(title, header, rows):
    print(f"{title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    a = p.parse_args()
    ec = EvalConfig.load(a.config)
    evals, benchmarks = {}, {}
    for r in ec.runs:
        out = Path(RunConfig.load(a.config.parent / r).train.out_dir)
        evals[out.name], benchmarks[out.name] = load(out / "eval_test/eval.json"), load(out / "benchmark.json")

    rows, centre = [], None
    for label, n in MAIN:
        e, b = evals.get(n), benchmarks.get(n)
        if e:
            centre = e["centre_guess"]
            cost = [f"{b['params_M']:.1f} M", f"{b['GMACs']:.1f}"] if b else ["-", "-"]
            accuracy = [f"{e['median']:.2f} m", pct(e["<10m"]), pct(e["<25m"]), pct(e["<100m"])]
            rows.append([label, *accuracy, f"{e['yaw_err']['median']:.1f} deg", *cost])
    if centre:
        accuracy = [f"{centre['median']:.0f} m", pct(centre["<10m"]), pct(centre["<25m"]), pct(centre["<100m"])]
        rows.append(["Tile center", *accuracy, "-", "-", "-"])
    header = ["Model", "Position", "<10 m", "<25 m", "<100 m", "Heading", "Params", "GMACs"]
    table("Table 1: pose estimation on the Lunar X-view test split (unknown heading)", header, rows)

    rows = []
    for label, n in VARIANTS:
        e, b = evals.get(n), benchmarks.get(n)
        if e:
            cost = (
                [f"{b['GMACs']:.1f}", f"{b['gpu_trt_fp16_ms']:.2f}", f"{b['cpu_ort_fp32_ms']:.0f}"] if b else ["-"] * 3
            )
            runtimes = [f"{b['trt_fp16']['median']:.2f} m", f"{b['ort_fp32']['median']:.2f} m"] if b else ["-"] * 2
            rows.append([label, *cost, f"{e['median']:.2f} m", pct(e["<25m"]), *runtimes])
    header = ["Variant", "GMACs", "GPU ms", "CPU ms", "Position", "<25 m", "TensorRT position", "ONNX Runtime position"]
    table("Table 2: smaller variants (GPU: TensorRT fp16, CPU: ONNX Runtime fp32, batch 1)", header, rows)

    rows = [[label, f"{e['median']:.2f} m", pct(e["<25m"])] for label, n in ABLATIONS if (e := evals.get(n))]
    table("Ablations (median position error)", ["Model", "Position", "<25 m"], rows)


if __name__ == "__main__":
    main()
