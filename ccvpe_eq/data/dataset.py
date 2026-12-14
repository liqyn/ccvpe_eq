"""CCVPE X-view dataset: GT-centred map tile with random offset, optional rotation/mirror/photometric/resolution aug."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset

from ..constants import SAT_PX
from ..params import AugRanges


def photo_aug(x, r):
    """Random gamma, contrast, brightness and noise on a [0, 1] image; r: AugRanges."""
    x = x ** np.random.uniform(*r.gamma)
    c = np.random.uniform(*r.contrast)
    x = np.clip(c * x + (1 - c) * x.mean(), 0, 1) * np.random.uniform(*r.brightness)
    return np.clip(x + np.random.normal(0, np.random.uniform(*r.noise_std), x.shape), 0, 1).astype(np.float32)


def pano_shift(g, r):
    """Random vertical shift of a full-res pano by pano_shift_deg (horizon moves; black fills the gap)."""
    s = int(round(np.random.uniform(*r.pano_shift_deg) * g.width / 360))  # cylindrical: px/deg = W/360 both axes
    out = Image.new(g.mode, g.size, 0)
    out.paste(g, (0, s))
    return out


def pid(r):
    return int(r["id"][:-4])


class XViewDataset(Dataset):
    """seed=None: random draws (train); seed set: fixed per-pano offsets/heading/rotation/aug (eval)."""

    def __init__(
        self,
        root,
        rows,
        map_img,
        bounds,
        tile_m,
        max_off,
        sigma_px,
        rand_heading,
        grd_hw,
        nbin,
        crop_top,
        norm,
        seed=None,
        aug=False,
        rot_eval=False,
        aug_photo=False,
        aug_res=False,
        aug_pano=False,
        ranges=None,
    ):
        self.root, self.rows, self.map, self.b = Path(root), rows, Image.fromarray(map_img), bounds
        self.tile_m, self.max_off, self.sigma, self.seed = tile_m, max_off, sigma_px, seed
        self.rand_heading, self.grd_hw, self.nbin = rand_heading, grd_hw, nbin
        self.aug, self.aug_photo, self.aug_res, self.aug_pano, self.r = (
            aug,
            aug_photo,
            aug_res,
            aug_pano,
            ranges or AugRanges(),
        )
        self.crop_top, self.norm = crop_top, norm

        def fixed(k, f):
            return np.array([f(np.random.default_rng([seed, *k, pid(r)])) for r in rows])

        self.offsets = fixed((), lambda g: g.uniform(-max_off, max_off, 2)) if seed is not None else None
        self.rots = fixed((1,), lambda g: g.uniform(0, 1)) if seed is not None and rand_heading else None
        self.ths = fixed((2,), lambda g: g.uniform(0, 360)) if seed is not None and rot_eval else None
        yy, xx = np.mgrid[:SAT_PX, :SAT_PX] + 0.5
        self.yy, self.xx = yy.astype(np.float32), xx.astype(np.float32)

    def __len__(self):
        return len(self.rows)

    def tensor(self, im):
        x = np.asarray(im, np.float32) / 255.0
        x = photo_aug(x, self.r) if self.aug_photo else x
        return ((torch.from_numpy(x) - self.norm[0]) / self.norm[1])[None].repeat(3, 1, 1)

    def sat_tile(self, cx, cy, th):
        """SAT_PX tile of tile_m metres centred at (cx, cy), rotated th deg CCW as displayed."""
        mpp = self.b["mpp"]  # source map resolution; tiles are resampled to tile_m / SAT_PX
        u, v = (cx - self.b["xmin"]) / mpp, (self.b["ymax"] - cy) / mpp
        c, s, sc = np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th)), self.tile_m / mpp / SAT_PX
        sat = self.map.transform(
            (SAT_PX, SAT_PX),
            Image.AFFINE,
            (sc * c, -sc * s, u - sc * (c - s) * SAT_PX / 2, sc * s, sc * c, v - sc * (s + c) * SAT_PX / 2),
            Image.BILINEAR,
        )
        if (
            self.aug_res and np.random.rand() < self.r.res_p
        ):  # simulate a coarser source map resampled to the same scale
            n = max(8, int(round(self.tile_m / np.random.uniform(*self.r.res_mpp))))
            sat = sat.resize((n, n), Image.BOX).resize((SAT_PX, SAT_PX), Image.BILINEAR)
        if self.aug_res and np.random.rand() < self.r.map_blur_p:
            sat = sat.filter(ImageFilter.GaussianBlur(np.random.uniform(*self.r.map_blur_m) * SAT_PX / self.tile_m))
        return sat

    def __getitem__(self, i):
        r = self.rows[i]
        if self.seed is not None:  # fixed per-pano draws for eval-time photo/res aug
            np.random.seed([self.seed, 3, pid(r)])
        de, dn = self.offsets[i] if self.offsets is not None else np.random.uniform(-self.max_off, self.max_off, 2)
        th = self.ths[i] if self.ths is not None else np.random.uniform(0, 360) if self.aug else 0.0
        sat = self.sat_tile(r["x"] - de, r["y"] - dn, th)
        g = Image.open(self.root / "train/panoramas" / r["id"]).convert("L")
        if self.aug_pano and np.random.rand() < self.r.pano_shift_p:
            g = pano_shift(g, self.r)
        g = g.crop((0, self.crop_top, g.width, g.height)).resize(self.grd_hw[::-1], Image.BILINEAR)
        if self.aug_pano and np.random.rand() < self.r.pano_blur_p:  # sigma in model-input px
            g = g.filter(ImageFilter.GaussianBlur(np.random.uniform(*self.r.pano_blur)))
        mpp = self.tile_m / SAT_PX
        c, s = np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th))
        dx, dy = de / mpp, -dn / mpp  # camera offset from tile centre in unrotated pixels (row down = south)
        gr, gc = SAT_PX / 2 - dx * s + dy * c, SAT_PX / 2 + dx * c + dy * s
        gt = np.exp(-((self.yy - gr) ** 2 + (self.xx - gc) ** 2) / (2 * self.sigma**2)).astype(np.float32)
        grd, rot = self.tensor(g), 0.0
        if self.rand_heading:  # CCVPE convention: roll by rot*W, angle = rot*360 (0 = tile up, counter-clockwise)
            rot = self.rots[i] if self.rots is not None else np.random.uniform(0, 1)
            grd = torch.roll(grd, int(round(rot * grd.shape[2])), dims=2)
        ang = (rot * 360 + th) % 360  # rotating the map moves the position and heading labels; the pano is unchanged
        if self.aug and np.random.rand() < self.r.mirror_p:  # mirroring flips map, pano and heading
            sat, gt, gc, ang, grd = (
                np.ascontiguousarray(np.asarray(sat)[:, ::-1]),
                np.ascontiguousarray(gt[:, ::-1]),
                SAT_PX - 1 - gc,
                -ang,
                torch.flip(grd, [2]),
            )
        ang %= 360
        nb, bw = self.nbin, 360 / self.nbin
        k, ratio = int(ang // bw), (ang % bw) / bw
        gt_ori = np.zeros([nb, SAT_PX, SAT_PX], np.float32)
        gt_ori[(nb - k) % nb], gt_ori[(nb - k - 1) % nb] = gt * (1 - ratio), gt * ratio
        return {
            "grd": grd,
            "sat": self.tensor(sat),
            "gt": torch.from_numpy(gt)[None],
            "gt_ori": torch.from_numpy(gt_ori),
            "ang": torch.tensor([np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))], dtype=torch.float32),
            "ang_deg": float(ang),
            "cam": torch.tensor([gr, gc], dtype=torch.float32) * mpp,
            "id": r["id"],
        }


def make_dataset(dc, mc, rows, map_img, bounds, grd_hw, **kw):
    """XViewDataset from Data/ModelConfigs; kw: seed and aug flags."""
    return XViewDataset(
        dc.root,
        rows,
        map_img,
        bounds,
        dc.tile_m,
        dc.max_off or dc.tile_m / 4,
        dc.sigma_px,
        dc.rand_heading,
        grd_hw,
        mc.nbin,
        dc.crop_top,
        mc.norm,
        **kw,
    )
