"""Config schemas for the YAMLs in config/: strict dataclasses, ${VAR} expanded from the environment."""

import dataclasses
import os
import re
from dataclasses import asdict, dataclass, field, fields

import yaml

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_env(obj):
    """Expand ${VAR} in every string; undefined variables raise."""
    if isinstance(obj, str):
        missing = sorted({v for v in _ENV.findall(obj) if v not in os.environ})
        if missing:
            raise KeyError(f"undefined in {obj!r}: {', '.join(missing)}")
        return _ENV.sub(lambda m: os.environ[m.group(1)], obj)
    if isinstance(obj, dict):
        return {k: expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_env(v) for v in obj]
    return obj


def from_dict(cls, d):
    """Build a (nested) dataclass from a dict; unknown keys raise."""
    d = dict(d or {})
    known = {f.name: f for f in fields(cls)}
    unknown = set(d) - set(known)
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    for k, v in d.items():
        t = known[k].type
        if dataclasses.is_dataclass(t):
            d[k] = from_dict(t, v)
        elif k in NESTED_DICTS.get(cls.__name__, {}):
            d[k] = {n: from_dict(NESTED_DICTS[cls.__name__][k], s) for n, s in (v or {}).items()}
    return cls(**d)


def load_yaml(path):
    with open(path) as f:
        return expand_env(yaml.safe_load(f) or {})


def save_yaml(cfg, path):
    with open(path, "w") as f:
        yaml.safe_dump(asdict(cfg), f, sort_keys=False)


@dataclass
class DataConfig:
    root: str = "${CCVPE_EQ_DATA}"
    gap_m: float = 1280.0  # train panos kept this far from held-out ones
    tile_m: float = 1280.0  # map tile side
    max_off: float | None = None  # GT offset half-range (m); null -> tile_m / 4
    sigma_px: float = 4.0  # GT heatmap sigma
    rand_heading: bool = True  # random pano roll (unknown heading)
    crop_top: int = 0  # pano rows dropped from the top before resizing
    block_grid: list[int] = field(default_factory=lambda: [3, 6])  # block split: map cells (cols, rows)
    block_test: list[int] = field(default_factory=lambda: [1, 3, 16, 17])  # test cells, row-major from the south-west
    block_val: list[int] = field(default_factory=lambda: [0, 4, 15])  # val cells; empty -> test doubles as val

    def __post_init__(self):
        self.root = expand_env(self.root)


@dataclass
class ModelConfig:
    nbin: int = 40  # orientation bins; 40 needs a 1280-wide pano
    grd_hw: list[int] = field(default_factory=lambda: [320, 1280])  # pano input (rows, cols)
    norm: list[float] = field(default_factory=lambda: [0.45, 0.225])  # input pixel mean, std
    readout_temp: float = 0.05  # softmax temperature of the heading readout from match scores
    dec_width: float = 1.0  # position decoder hidden-width multiplier
    equivariant: bool = True  # false: plain convs, map encoded once (ablation)


@dataclass
class AugRanges:
    mirror_p: float = 0.5  # with rotate: chance to mirror map, pano and heading
    gamma: list[float] = field(default_factory=lambda: [0.8, 1.2])
    contrast: list[float] = field(default_factory=lambda: [0.8, 1.2])  # scale around the image mean
    brightness: list[float] = field(default_factory=lambda: [0.8, 1.2])  # multiplicative
    noise_std: list[float] = field(default_factory=lambda: [0.0, 0.02])  # Gaussian sigma on [0, 1] pixels
    res_p: float = 0.8  # chance to degrade the map
    res_mpp: list[float] = field(default_factory=lambda: [5.0, 20.0])  # simulated source resolution (m/px)
    map_blur_p: float = 0.5  # with res: chance of a Gaussian map blur
    map_blur_m: list[float] = field(default_factory=lambda: [0.0, 10.0])  # sigma (m)
    pano_shift_p: float = 0.5
    pano_shift_deg: list[float] = field(default_factory=lambda: [-2.0, 2.0])  # vertical horizon shift
    pano_blur_p: float = 0.5
    pano_blur: list[float] = field(default_factory=lambda: [0.0, 3.0])  # Gaussian sigma, model-input px


@dataclass
class AugConfig:
    rotate: bool = False  # continuous map rotation + mirror
    photo: bool = False  # gamma/contrast/brightness/noise on map and pano
    res: bool = False  # map blur via a coarser simulated source
    pano: bool = False  # pano blur + vertical horizon shift
    ranges: AugRanges = field(default_factory=AugRanges)


@dataclass
class TrainConfig:
    out_dir: str
    batch_size: int
    workers: int
    init: str | None = None  # weights to start from
    init_drop: list[str] = field(default_factory=list)  # state-dict prefixes left freshly initialised
    epochs: int = 40
    iters: int | None = 2000  # per epoch; null -> full epoch
    lr: float = 1e-4
    cosine: bool = True  # cosine lr decay over epochs
    lr_floor: float = 0.01  # cosine ends at lr * lr_floor
    w_nce: float = 1e4
    w_ori: float = 10.0
    max_val_batches: int | None = None
    save_every: int = 0  # also keep checkpoints/epoch_<i>.pt (0-based) every N epochs; 0 -> off
    aug: AugConfig = field(default_factory=AugConfig)


@dataclass
class RunConfig:
    train: TrainConfig
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    @classmethod
    def load(cls, path):
        return from_dict(cls, load_yaml(path))


@dataclass
class Scenario:
    part: str = "test"  # test | val
    rot: bool = False  # map rotated by a fixed random angle per pano
    photo: bool = False  # fixed per-pano photometric aug
    res: bool = False  # fixed per-pano map resolution aug
    tile_m: float | None = None  # map tile side; null -> the run's
    max_batches: int | None = None


@dataclass
class EvalConfig:
    runs: list[str]  # run configs, relative to the eval config; weights are read from their out_dir
    batch_size: int
    workers: int
    weights: str = "best.pt"  # relative to each run's out_dir
    aug: AugRanges = field(default_factory=AugRanges)  # ranges for scenarios with photo/res
    scenarios: dict = field(default_factory=lambda: {"test": Scenario()})  # name -> Scenario; writes <run>/eval_<name>

    @classmethod
    def load(cls, path):
        return from_dict(cls, load_yaml(path))


NESTED_DICTS = {"EvalConfig": {"scenarios": Scenario}}
