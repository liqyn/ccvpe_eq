# CCVPE-Eq

CCVPE-Eq estimates the position and heading of a lunar rover from a single surface panorama and an orbital image tile. The heading is measured relative to the tile.

## Demo

```bash
git clone --recursive https://github.com/liqyn/ccvpe_eq.git
cd ccvpe_eq
pip install -e .
scripts/demo.sh
```

![Demo output](docs/demo.png)

The demo downloads the released model and five test pairs, localizes each panorama, and saves `demo.png` with the inference time. It also opens the plot in a window when a display is available. Green is the truth and red the estimate. It needs a CUDA GPU but not the dataset. `ccvpe_eq/demo.py` shows how to call the model from your own code.

## Reproducing the results

```bash
pip install -e '.[bench]'                  # TensorRT and ONNX Runtime for the speed benchmark
export CCVPE_EQ_DATA=/path/to/xview        # see Data below
export CCVPE_EQ_RESULTS=/path/to/results
scripts/reproduce.sh
```

This downloads all 9 released models (the released model, the variants and the ablations), evaluates them on the test split with north-up and with rotated tiles, benchmarks speed, and writes the tables to `$CCVPE_EQ_RESULTS/tables.md`.

## Method

CCVPE-Eq is a modified version of [CCVPE](https://github.com/tudelft-iv/CCVPE) (Xia et al., TPAMI 2024) with three changes:

- The map branch is equivariant to 90° rotations. The tile is encoded at four rotations with shared weights, and the decoder uses C4 group convolutions.
- The panorama is resized to 1,280 columns instead of 640, which gives 40 heading bins of 9° instead of 20 of 18°.
- The heading is read from the matching scores at the predicted position. CCVPE's orientation decoder is used only as a training loss.

Models are trained and tested on simulated data from the ESA [Lunar X-view](https://kelvins.esa.int/lunar-x-view/data/) dataset. The orbital tile covers 1.28 × 1.28 km, and the rover is assumed to lie within ±320 m of its center in each axis. No heading prior is given. Tiles are rotated by a random angle during training, so the heading is measured counter-clockwise from the top of the tile rather than from north.

## Results

Test split, 2,315 panoramas. Each panorama is rolled by a random angle, so its heading is unknown, and the tiles are north-up as in the dataset. Errors are medians, computed in PyTorch with bfloat16 autocast.

| Model | Position | < 10 m | < 25 m | < 100 m | Heading | GMACs | GPU | CPU |
|---|---|---|---|---|---|---|---|---|
| CCVPE-Eq (`full_320_rows`, released) | 8.59 m | 58.4% | 85.0% | 88.6% | 2.0° | 17.1 | 3.49 ms | 125 ms |
| CCVPE-Eq small (`quarter_decoder_320_rows`) | 9.52 m | 53.4% | 85.9% | 90.0% | 2.1° | 6.3 | 3.10 ms | 77 ms |
| Tile center | 255 m | 0.2% | 0.7% | 7.5% | – | – | – | – |

With each test tile rotated by a random angle (`rot: true` in an eval scenario), the median errors are 8.75 m for the released model and 9.66 m for the small model, with 84.4% and 87.0% within 25 m.

Costs are per panorama at batch size 1; the map features are computed once per tile and are not included. GPU: TensorRT fp16 on a laptop RTX 4090. CPU: ONNX Runtime on an Intel Core i9 with four threads. `python -m ccvpe_eq.deploy.trt <run.yaml>` exports the model to ONNX and TensorRT; it keeps normalization and matching in fp32, because in fp16 the sum of squares in the L2 normalization overflows and the model fails.

### Variants

Each variant starts from the released model and is fine-tuned for 20 epochs with a narrower position decoder or a panorama resized to fewer rows. `full_320_rows_extra_epochs` is the control for the row variants: it re-initialises the same panorama layers but keeps 320 rows.

| Config | GMACs | GPU | CPU | Position | < 25 m |
|---|---|---|---|---|---|
| `full_320_rows` (released) | 17.1 | 3.49 ms | 125 ms | 8.59 m | 85.0% |
| `full_320_rows_extra_epochs` | 17.1 | 3.66 ms | 134 ms | 8.20 m | 88.5% |
| `full_256_rows` | 16.4 | 3.33 ms | 122 ms | 8.03 m | 89.6% |
| `full_160_rows` | 15.5 | 3.05 ms | 105 ms | 10.60 m | 76.5% |
| `half_decoder_320_rows` | 9.3 | 3.23 ms | 101 ms | 9.02 m | 86.5% |
| `quarter_decoder_320_rows` (small) | 6.3 | 3.10 ms | 77 ms | 9.52 m | 85.9% |

## Data

Download `train.zip` from [Zenodo](https://doi.org/10.5281/zenodo.23657140) and extract it. `CCVPE_EQ_DATA` is the directory that contains `train/`. The map is split into a 3 × 6 grid of blocks; blocks 1, 3, 16 and 17 are the test set and blocks 0, 4 and 15 the validation set (`block_test`, `block_val` in the configs). Training panoramas within 1.28 km of a validation or test panorama are dropped. The validation blocks border test blocks, and validation is used to select checkpoints.

## Training

Each config trains one model, starting from the model named by its `init`, and keeps the epoch with the lowest validation median as `best.pt`. The released model takes two runs:

```bash
python -m ccvpe_eq.train ccvpe_eq/config/stage1.yaml          # 40 epochs from ImageNet weights
python -m ccvpe_eq.train ccvpe_eq/config/full_320_rows.yaml   # 20 epochs from stage1, 320-row panorama
```

The variants in `ccvpe_eq/config/variants/` each start from `full_320_rows`; the ablations in `ccvpe_eq/config/ablation/` start from their own `*_stage1`. To evaluate, list runs in a config like `ccvpe_eq/config/eval.yaml` and run

```bash
python -m ccvpe_eq.eval ccvpe_eq/config/eval.yaml
```

Config fields are documented in `ccvpe_eq/params.py`.

## Repository layout

```
ccvpe_eq/models/ccvpe_eq.py   model: rotated map encoding, group convolutions, matching
ccvpe_eq/data/                Lunar X-view loading, splits, augmentation
ccvpe_eq/training/            loss and training loop
ccvpe_eq/evaluation/          position and heading metrics
ccvpe_eq/deploy/trt.py        ONNX and TensorRT export
ccvpe_eq/demo.py              five-sample demo: loading, inference, plot, timing
ccvpe_eq/benchmark.py         MACs, latency and runtime accuracy
ccvpe_eq/tables.py            result tables
ccvpe_eq/config/              training and evaluation configs
scripts/demo.sh               runs the demo
scripts/reproduce.sh          download, evaluate, benchmark, tabulate
```

## License

GPL-3.0, following CCVPE. Copyright (c) 2026 Qingyuan (Andy) Li. The demo samples are from the Lunar X-view dataset, CC BY 4.0.

## Acknowledgements

This code builds on [CCVPE](https://github.com/tudelft-iv/CCVPE) by Zimin Xia, Olaf Booij and Julian F. P. Kooij, including its modified copy of [EfficientNet-PyTorch](https://github.com/lukemelas/EfficientNet-PyTorch) by Luke Melas-Kyriazi (Apache-2.0). The Lunar X-view dataset is by Hong Minh Nguyen, Marcus Märtens and Pietro Fanti.
