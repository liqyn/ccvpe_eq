"""Import shim for the unpackaged CCVPE submodule (third_party/CCVPE)."""

import importlib.util
import sys
import types
from pathlib import Path

_DIR = Path(__file__).resolve().parents[2] / "third_party/CCVPE"
assert (_DIR / "models.py").exists(), f"{_DIR} is empty; run git submodule update --init"


def _load(name, path, **kw):
    spec = importlib.util.spec_from_file_location(name, path, **kw)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Stubs for unused imports in CCVPE/models.py, removed after loading because matplotlib checks for IPython
_STUBS = {
    "IPython": types.ModuleType("IPython"),
    "IPython.display": types.SimpleNamespace(Image=None),
    "torch.utils.tensorboard": types.SimpleNamespace(SummaryWriter=None),
}
_added = [k for k in _STUBS if k not in sys.modules]
sys.modules.update({k: _STUBS[k] for k in _added})
# CCVPE's bundled efficientnet_pytorch differs from the PyPI package (circular padding), so it is loaded by path
_load(
    "efficientnet_pytorch",
    _DIR / "efficientnet_pytorch/__init__.py",
    submodule_search_locations=[str(_DIR / "efficientnet_pytorch")],
)
_m = _load("ccvpe_models", _DIR / "models.py")
for _k in _added:
    del sys.modules[_k]
CVM_VIGOR, EfficientNet, permute_channels = _m.CVM_VIGOR, _m.EfficientNet, _m.permute_channels
