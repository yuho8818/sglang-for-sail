"""Static FP8 projections for DSV4.1 verification and DSpark draft.

Keep ordinary NK weights for prefill, other graph sizes and fallback. Packed
tensors belong to the layer so that overlapping streams share only read-only
weights. Repacking after a checkpoint reload preserves graph addresses.
"""

from typing import NamedTuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


def _weight(layer, n, k):
    w = getattr(layer, "weight", None)
    s = getattr(layer, "weight_scale", None)
    if (
        w is None
        or s is None
        or getattr(layer, "bias", None) is not None
        or getattr(layer, "input_scale", None) is not None
        or w.shape not in ((n, k), (k, n))
        or s.numel() != n
    ):
        return None
    return (w if w.shape == (n, k) else w.t()), s.reshape(n, 1)


def _pack(pair):
    if pair is None:
        return None
    w, s = pair
    if (
        not w.is_cuda
        or w.dtype != torch.float8_e4m3fn
        or s.dtype != torch.float32
        or w.device != s.device
        or s.shape != (*w.shape[:-1], 1)
    ):
        return None
    prop = torch.cuda.get_device_properties(w.device)
    if prop.name != "ZW-M890P" or prop.multi_processor_count != 39:
        return None

    import deep_gemm as dg

    if not hasattr(dg, "prepare_b64_projection_weights") or not hasattr(
        dg, "fp8_b64_projection"
    ):
        return None
    return dg.prepare_b64_projection_weights(w.detach(), s.detach())


class _DraftShared(NamedTuple):
    weight: torch.Tensor
    scale: torch.Tensor


def _update(owner, pair, *, draft=False):
    active = getattr(owner, "_ppu_b64", None)
    packed = _pack(pair)
    if packed is None:
        if active is not None:
            raise RuntimeError("Packed projection no longer supported after reload")
        return
    if active is None:
        owner._ppu_b64 = _DraftShared(*packed) if draft else packed
    else:
        for dst, src in zip(active, packed):
            if dst.device != src.device or dst.shape != src.shape:
                raise RuntimeError("Packed projection layout changed; recapture graphs")
            dst.copy_(src)


def prepare_shared(shared, *, draft=False):
    if shared is not None:
        for layer, n, k in (
            (shared.gate_up_proj, 4608, 5120),
            (shared.down_proj, 5120, 2304),
        ):
            _update(layer, _weight(layer, n, k), draft=draft)


def prepare_output(attn):
    a = getattr(attn, "mega_wo_a", None)
    if attn.attn_tp_size != 1 or a is None or a[0].shape != (8, 1024, 4096):
        if hasattr(attn, "_ppu_b64"):
            raise RuntimeError("WO layout changed after graph capture")
        return
    b = _weight(attn.wo_b, 5120, 8192)
    if b is not None or hasattr(attn.wo_b, "_ppu_b64"):
        _update(attn.wo_b, b)
        _update(attn, a)


def _valid(t, device, dtype):
    return (
        t.device == device
        and t.dtype == dtype
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
    )


def _projection_op(m):
    import deep_gemm as dg

    if m == 256:
        return dg.fp8_b64_projection
    return getattr(dg, "fp8_decode_projection", None)


def project(x, sx, packed, out):
    """Return False before writing anything when the ordinary path is required."""
    if packed is None or torch.compiler.is_compiling():
        return False
    if x.ndim != 2:
        return False
    m = x.shape[0]
    w, sw = packed
    # W13 stores [tiles, K/128, 128, 128]. W2 stores [K/128, N, 128].
    k = w.shape[-3] * 128
    if isinstance(packed, _DraftShared):
        # Three rows per request. Keep W2 on the general dispatcher at
        # 48 and 192 rows; packing it lengthens the two-stream critical path.
        if m not in ((24, 48, 96, 192) if k == 5120 else (24, 96, 768)):
            return False
    elif m not in (32, 64, 96, 128, 192, 256, 512, 768, 1024):
        return False
    if (
        (m == 192 and k != 5120)
        or (m > 256 and k != 2304)
        or not _valid(x, w.device, torch.float8_e4m3fn)
        or not _valid(sx, w.device, torch.float32)
        or not _valid(out, w.device, torch.bfloat16)
        or x.shape[1] != k
        or out.shape != (m, sw.shape[0])
        or sx.numel() != m
    ):
        return False
    op = _projection_op(m)
    if op is None:
        return False
    op((x, sx.view(m, 1)), packed, out)
    return True


@cache_once
def _wo_quant_module():
    return load_jit(
        "ppu_dsv41_wo_quant",
        cuda_files=["gemm/ppu_dsv41_wo_quant.cuh"],
        cuda_wrappers=[("run", "wo_quant")],
    )


def output_projection(attn, x, sx):
    # At 128 rows the fused output path wins once requantization is included.
    if x.ndim != 3 or x.shape[0] not in (32, 64, 96, 256):
        return None
    m = x.shape[0]
    a = getattr(attn, "_ppu_b64", None)
    b = getattr(attn.wo_b, "_ppu_b64", None)
    if (
        a is None
        or b is None
        or torch.compiler.is_compiling()
        or x.shape != (m, 8, 4096)
        or sx.shape not in ((m, 8), (m, 8, 1))
        or not _valid(x, a[0].device, torch.float8_e4m3fn)
        or not _valid(sx, a[0].device, torch.float32)
        or b[0].device != x.device
    ):
        return None
    op = _projection_op(m)
    if op is None:
        return None

    mid = x.new_empty((m, 8, 1024), dtype=torch.bfloat16)
    op((x, sx.view(m, 8, 1)), a, mid)
    q = (x.new_empty((m, 8192)), sx.new_empty((m, 1)))
    _wo_quant_module().run(mid.flatten(1), *q)
    out = x.new_empty((m, 5120), dtype=torch.bfloat16)
    op(q, b, out)
    return out
