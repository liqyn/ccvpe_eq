"""CCVPE with a C4-equivariant map side; channel c*4 + s, and a 90 deg map turn maps f[s] -> rot(f[s-1])."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._ccvpe import CVM_VIGOR, permute_channels

R90 = torch.tensor([[0.0, -1.0], [1.0, 0.0]])  # heading vector (cos, sin) -> heading + 90 deg


class GConv(nn.Module):
    """C4 group (transposed) conv: [ti trivial | ri regular fields] -> ro regular fields, `to` trivial or a 2-vector."""

    def __init__(self, ti, ri, ro=0, to=0, vec=False, k=3, transposed=False):
        super().__init__()
        self.ti, self.ri, self.ro, self.to, self.vec, self.k, self.tr = ti, ri, ro, to, vec, k, transposed
        fan = (ti + 4 * ri) * k * k
        b = 1 / math.sqrt(fan)

        def u(*s):
            return nn.Parameter(torch.empty(*s).uniform_(-b, b))

        if ro:
            self.wt = u(ro, ti, k, k) if ti else None
            self.wr = u(ro, ri, 4, k, k)
            self.bias = u(ro)
        else:
            assert ti == 0
            self.wr = u(2 if vec else to, ri, k, k)
            self.bias = None if vec else u(to)
        self.frozen = None

    def freeze(self):
        """Build the kernel once for inference; call after loading weights."""
        with torch.no_grad():
            self.frozen = self.kernel()

    def kernel(self):
        k = self.k
        if self.ro:
            ks = []
            for r in range(4):
                parts = [] if self.wt is None else [torch.rot90(self.wt, r, (2, 3))]
                parts.append(torch.rot90(torch.roll(self.wr, r, 2), r, (3, 4)).reshape(self.ro, 4 * self.ri, k, k))
                ks.append(torch.cat(parts, 1))
            return torch.stack(ks, 1).reshape(4 * self.ro, -1, k, k), self.bias.repeat_interleave(4)
        ks = []
        for s in range(4):
            w = torch.rot90(self.wr, s, (2, 3))
            if self.vec:
                w = torch.einsum("ij,jckl->ickl", torch.linalg.matrix_power(R90.to(w), s), w)
            ks.append(w)
        return torch.stack(ks, 2).reshape(self.wr.shape[0], 4 * self.ri, k, k), self.bias

    def forward(self, x):
        w, b = self.frozen if self.frozen is not None and not self.training else self.kernel()
        if self.tr:
            return F.conv_transpose2d(x, w.transpose(0, 1), b, stride=2)
        return F.conv2d(x, w, b, padding=self.k // 2)


class PConv(nn.Module):
    """Plain (transposed) conv with GConv's channel counts; non-equivariant ablation."""

    def __init__(self, ti, ri, ro=0, to=0, vec=False, k=3, transposed=False):
        super().__init__()
        ci, co = ti + 4 * ri, 4 * ro if ro else (2 if vec else to)
        self.c = (
            nn.ConvTranspose2d(ci, co, k, stride=2)
            if transposed
            else nn.Conv2d(ci, co, k, padding=k // 2, bias=not vec)
        )

    def forward(self, x):
        return self.c(x)


def gdouble(ri, ro, mid=None, G=GConv):
    return nn.Sequential(G(0, ri, mid or ro), nn.ReLU(inplace=True), G(0, mid or ro, ro))


class CCVPEEq(CVM_VIGOR):
    SECTOR = (0, 3, 2, 1)  # map piece matched to each pano quarter, so a map rot90 shifts the bins like the labels

    def __init__(self, nbin, grd_rows, circular_padding=True, dec_width=1.0, equivariant=True):
        super().__init__(None, circular_padding)  # CVM_VIGOR stores device but never uses it
        self.nbin, self.nrot = nbin, 4 if equivariant else 1  # plain: map encoded once, north-up
        G, R = GConv if equivariant else PConv, self.nrot
        for lvl, c in enumerate((64, 32, 16, 8, 4, 2), 1):  # descriptor length c * 20 * (W/32) / nbin = 4 * m[lvl]
            setattr(
                self,
                f"grd_feature_to_descriptor{lvl}",
                nn.Sequential(
                    nn.Conv2d(1280, c * 20 // nbin, 1),
                    permute_channels(0, 2, 3, 1),
                    nn.Conv2d(grd_rows, 1, 1),
                    nn.Flatten(start_dim=1),
                ),
            )
        for n in ["sat_feature_to_descriptors"] + [
            f"{p}{i}{o}" for p in ("deconv", "conv") for i in range(1, 7) for o in ("", "_ori")
        ]:
            delattr(self, n)
        self.skip_proj = nn.ModuleList([nn.Conv2d(c, c // R, 1) for c in (320, 112, 40, 24, 16)])
        self.sat_desc = nn.Linear(1280 * 2 * 2, 1280 // R)
        self.m = [320, 160, 80, 40, 20, 10]  # regular fields of the matched sat feature per level
        sk = [80, 28, 10, 6, 4]

        def w(c):
            return max(1, int(c * dec_width))

        uo = [w(o) for o in (256, 80, 40, 20, 10)]
        self.up = nn.ModuleList([G(1, m, o, k=2, transposed=True) for m, o in zip(self.m, uo + [4])])
        self.cv = nn.ModuleList(
            [gdouble(o + s, m, w(m), G=G) for o, s, m in zip(uo, sk, self.m[1:])]
            + [nn.Sequential(G(0, 4, 4), nn.ReLU(inplace=True), G(0, 4, to=1))]
        )
        oc = [320 + nbin // 4, 160, 64, 32, 16, 8]
        self.up_o = nn.ModuleList([G(0, i, o, k=2, transposed=True) for i, o in zip(oc, (256, 64, 32, 16, 8, 4))])
        self.cv_o = nn.ModuleList(
            [gdouble(o + s, n, G=G) for o, s, n in zip((256, 64, 32, 16, 8), sk, oc[1:])]
            + [nn.Sequential(G(0, 4, 4), nn.ReLU(inplace=True), G(0, 4, vec=True))]
        )

    def to_bins(self, x, m):  # regular (c*4+s) -> CCVPE bin layout (sector*m + c)
        B, _, H, W = x.shape
        return x.view(B, m, 4, H, W)[:, :, list(self.SECTOR)].transpose(1, 2).reshape(B, 4 * m, H, W)

    def from_bins(self, x, m):
        B, _, H, W = x.shape
        inv = [self.SECTOR.index(s) for s in range(4)]
        return x.view(B, 4, m, H, W)[:, inv].transpose(1, 2).reshape(B, 4 * m, H, W)

    def match(self, g, s):
        g, s = F.normalize(g, dim=1), F.normalize(s, dim=1)
        st = g.shape[1] // self.nbin
        # roll(g, i*st) as slice+cat (ONNX export rejects roll by 0); rolling g == rolling s the other way
        G = torch.stack([g] + [torch.cat([g[:, -i * st :], g[:, : -i * st]], 1) for i in range(1, self.nbin)], 1)
        return torch.einsum("bnc,bchw->bnhw", G, s)

    def freeze_kernels(self):
        """Inference only: cache every GConv kernel (call after loading weights)."""
        for m in self.modules():
            if isinstance(m, GConv):
                m.freeze()

    def encode_map(self, sat):
        """Map side -> (sd, skips); pano-independent, so it can be precomputed per tile."""
        B, R = sat.shape[0], self.nrot
        sv, ms = self.sat_efficientnet.extract_features_multiscale(
            torch.cat([torch.rot90(sat, -r, (2, 3)) for r in range(R)])
        )

        def lift(t):  # [4B, C, H, W] copies of rot^-r(map) -> regular [B, 4C, H, W]
            if R == 1:
                return t
            t = torch.stack([torch.rot90(t[r * B : (r + 1) * B], r, (2, 3)) for r in range(4)], 2)
            return t.reshape(B, -1, *t.shape[-2:])

        skips = [lift(p(ms[i])) for p, i in zip(self.skip_proj, (15, 10, 4, 2, 0))]
        b4, c, h, w = sv.shape
        chunks = sv.reshape(b4, c, 8, h // 8, 8, w // 8).permute(0, 2, 4, 1, 3, 5).reshape(b4 * 64, c, h // 8, w // 8)
        cells = self.sat_desc(chunks.flatten(1)).reshape(b4, 64, -1)
        return lift(cells.reshape(b4, 8, 8, -1).permute(0, 3, 1, 2)), skips

    def decode_pos(self, grd, sd, skips):
        """Pano + encoded map -> (position logits map, per-level matching scores)."""
        gv = self.grd_efficientnet.extract_features(grd)
        gd = [getattr(self, f"grd_feature_to_descriptor{i}")(gv) for i in range(1, 7)]
        x, scores = sd, []
        for i in range(6):
            sc = self.match(gd[i], self.to_bins(x, self.m[i]))
            scores.append(sc)
            x = self.up[i](torch.cat([sc.max(1, keepdim=True)[0], F.normalize(x, dim=1)], 1))
            x = self.cv[i](torch.cat([x, skips[i]], 1) if i < 5 else x)
        return x, scores

    def localize(self, grd, sd, skips):
        """Inference without the orientation decoder; same output layout as forward."""
        x, scores = self.decode_pos(grd, sd, skips)
        return (x.flatten(1), None, None, *scores)

    def forward(self, grd, sat):
        sd, skips = self.encode_map(sat)
        if not self.training:
            return self.localize(grd, sd, skips)
        x, scores = self.decode_pos(grd, sd, skips)
        logits = x.flatten(1)
        heatmap = F.softmax(logits, -1).reshape(x.shape)
        xo = torch.cat([self.from_bins(scores[0], self.nbin // 4), F.normalize(sd, dim=1)], 1)
        for i in range(5):
            xo = self.cv_o[i](torch.cat([self.up_o[i](xo), skips[i]], 1))
        xo = F.normalize(self.cv_o[5](self.up_o[5](xo)), p=2, dim=1)
        return (logits, heatmap, xo, *scores)
