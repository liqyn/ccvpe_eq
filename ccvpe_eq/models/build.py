"""Model factory."""

from .ccvpe_eq import CCVPEEq


def from_config(mc):
    """(model, pano size) from a ModelConfig."""
    grd_hw = tuple(mc.grd_hw)
    assert mc.nbin % 4 == 0 and grd_hw[1] == 32 * mc.nbin, "need nbin divisible by 4 and pano width 32 * nbin"
    return CCVPEEq(mc.nbin, grd_hw[0] // 32, dec_width=mc.dec_width, equivariant=mc.equivariant), grd_hw
