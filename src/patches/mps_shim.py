"""Run the CUDA-only RALMIS code on Apple-silicon GPUs (MPS) without editing method code.

Imported first by run.py / train_supervised.py. It redirects `.cuda()` and the
`torch.cuda.*` helpers the code base calls to the MPS device. Acquisition rules,
model architecture, losses and metrics are untouched.

MPS has no float64 support, so float64 tensors are cast to float32 when moved
to the device (the BraTS pipeline already stores images as float32).
"""
import torch
import torch.nn as nn

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _tensor_to_dev(self, *args, **kwargs):
    t = self.float() if self.dtype == torch.float64 else self
    return t.to(DEV, non_blocking=kwargs.get("non_blocking", False))


def _module_to_dev(self, *args, **kwargs):
    return self.to(DEV)


torch.Tensor.cuda = _tensor_to_dev
nn.Module.cuda = _module_to_dev

_c = torch.cuda
_c.is_available = lambda: True
_c.device_count = lambda: 1
_c.current_device = lambda: 0
_c.set_device = lambda *a, **k: None
_c.empty_cache = (lambda: torch.mps.empty_cache()) if DEV.type == "mps" else (lambda: None)
_c.manual_seed = lambda s: torch.mps.manual_seed(s) if DEV.type == "mps" else None
_c.manual_seed_all = _c.manual_seed
_c.memory_allocated = lambda *a, **k: torch.mps.current_allocated_memory() if DEV.type == "mps" else 0
_c.max_memory_allocated = lambda *a, **k: torch.mps.driver_allocated_memory() if DEV.type == "mps" else 0
_c.get_rng_state_all = lambda: [torch.mps.get_rng_state()] if DEV.type == "mps" else []
_c.set_rng_state_all = lambda s: torch.mps.set_rng_state(s[0]) if (DEV.type == "mps" and s) else None

_orig_load = torch.load


def _load(f, *args, map_location=None, **kwargs):
    kwargs.setdefault("weights_only", False)
    if map_location is None or (isinstance(map_location, str) and map_location.startswith("cuda")):
        map_location = "cpu"
    return _orig_load(f, *args, map_location=map_location, **kwargs)


torch.load = _load

# macOS starts DataLoader workers with "spawn", which re-imports the whole code
# base every epoch (~30 s each). Persistent workers are unsafe here because the
# active-learning training set changes every round, so load data in the main
# process instead (override with UGA_WORKERS=<n>). Data values are unchanged.
import os
import torch.utils.data as _tud

_WORKERS = int(os.environ.get("UGA_WORKERS", "0"))
_orig_dl_init = _tud.DataLoader.__init__


def _dl_init(self, *args, **kwargs):
    kwargs["num_workers"] = _WORKERS
    _orig_dl_init(self, *args, **kwargs)


_tud.DataLoader.__init__ = _dl_init

# run.py prints GPU info with `nvidia-smi` (diagnostic only); skip it on macOS.
import subprocess as _sp

_orig_call = _sp.call


def _call(args, *a, **k):
    if isinstance(args, (list, tuple)) and args and args[0] == "nvidia-smi":
        print("[mps_shim] skipped nvidia-smi (Apple GPU: MPS)")
        return 0
    return _orig_call(args, *a, **k)


_sp.call = _call
if os.environ.get("UGA_SHIM_QUIET") is None:
    os.environ["UGA_SHIM_QUIET"] = "1"
    print(f"[mps_shim] CUDA calls redirected to {DEV}; DataLoader workers = {_WORKERS}")
