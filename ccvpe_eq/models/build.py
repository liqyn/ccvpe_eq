"""Model factory."""

import contextlib

from ._ccvpe import EfficientNet
from .ccvpe_eq import CCVPEEq


@contextlib.contextmanager
def _skip_imagenet():
    """Build EfficientNet without downloading ImageNet weights."""
    orig = EfficientNet.__dict__["from_pretrained"]
    EfficientNet.from_pretrained = classmethod(lambda cls, name, circular, **kw: cls.from_name(name, circular))
    try:
        yield
    finally:
        EfficientNet.from_pretrained = orig


def from_config(mc, imagenet=True):
    """(model, pano size) from a ModelConfig; imagenet=False when trained weights will be loaded."""
    grd_hw = tuple(mc.grd_hw)
    assert mc.nbin % 4 == 0 and grd_hw[1] == 32 * mc.nbin, "need nbin divisible by 4 and pano width 32 * nbin"
    with contextlib.nullcontext() if imagenet else _skip_imagenet():
        net = CCVPEEq(mc.nbin, grd_hw[0] // 32, dec_width=mc.dec_width, equivariant=mc.equivariant)
    return net, grd_hw
