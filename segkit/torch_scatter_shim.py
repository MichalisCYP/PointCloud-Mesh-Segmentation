"""Minimal stand-in for the `torch_scatter` package (only `segment_csr`), built on PyTorch's
native `torch.segment_reduce`. Used by Utonia/PTv3 pooling; the prebuilt torch-scatter wheel
does not load against PyTorch 2.10 on Windows.

    import segkit.torch_scatter_shim  # before importing utonia
"""
import sys
import types

import torch


def segment_csr(src, indptr, out=None, reduce="sum"):
    """Reduce rows of `src` over CSR segments [indptr[i], indptr[i+1]) along dim 0."""
    res = torch.segment_reduce(src, reduce, offsets=indptr.to(torch.long), axis=0, unsafe=True)
    if out is not None:
        out.copy_(res)
        return out
    return res


def install():
    """Register as `torch_scatter` unless a working package is already importable."""
    try:
        import torch_scatter  # noqa: F401
        return False
    except Exception:
        sys.modules.pop("torch_scatter", None)
    mod = types.ModuleType("torch_scatter")
    mod.segment_csr = segment_csr
    sys.modules["torch_scatter"] = mod
    return True


install()
