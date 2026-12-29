"""Optional Shared-only snapshot, after the call site's shape and buffer checks."""

import torch
import triton
import triton.language as tl

from sglang.srt.layers.quantization.ppu_mxfp4_utils import _downcast_to_mxfp4
from sglang.srt.layers.quantization.ppu_shared_mxfp4_input import SharedMxfp4Input
from sglang.srt.utils import get_device_sm
from sglang.srt.utils.device import is_sail


@triton.jit
def _guarded_snapshot(
    out_codes,
    stride_code_row,
    stride_code_col: tl.constexpr,
    out_scales,
    stride_pair,
    stride_scale_row,
    hidden,
    stride_hidden_row,
    stride_hidden_col,
    rows,
    padded_width,
    width,
    codes,
    scales,
):
    # Match _downcast_to_mxfp4's program IDs. One 32 x 128 program owns
    # 32 x 64 code bytes and 32 x 2 uint16 pairs. No partial tiles admitted.
    row0 = tl.program_id(0) * 32
    k = tl.program_id(1)
    i = tl.arange(0, 64)
    row = row0 + i // 2
    pair = k * 2 + i % 2
    packed = tl.load(scales + row * 80 + pair)
    u = packed.to(tl.int32)
    lo = u & 255
    hi = u >> 8
    bad = (lo < 92) | (lo > 253) | (hi < 92) | (hi > 253)
    if tl.max(bad.to(tl.int32), axis=0) != 0:
        # Inline the original JIT function using unshifted base pointers. It
        # reads both program IDs itself and applies the same clamp and rounding.
        _downcast_to_mxfp4(
            out_codes,
            stride_code_row,
            stride_code_col,
            out_scales,
            stride_pair,
            stride_scale_row,
            hidden,
            stride_hidden_row,
            stride_hidden_col,
            rows,
            padded_width,
            width,
            32,
            128,
            0,
        )
    else:
        j = tl.arange(0, 2048)
        offset = (row0 + j // 64) * 2560 + k * 64 + j % 64
        tl.store(out_codes + offset, tl.load(codes + offset))
        tl.store(out_scales + pair * stride_pair + row * stride_scale_row, packed)


def _matrix(t, n, columns, dtype, device):
    return (
        isinstance(t, torch.Tensor)
        and t.dtype == dtype
        and t.device == device
        and tuple(t.shape) == (n, columns)
        and t.stride() == (columns, 1)
        and not t.is_neg()
        and t.data_ptr() % 16 == 0
    )


def _is_tagged_input(hidden, codes, scales):
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 2 or not hidden.is_cuda:
        return False
    n, dev = hidden.shape[0], hidden.device
    if not (
        n in (2048, 8192, 16384, 32768, 65536)
        and _matrix(hidden, n, 5120, torch.bfloat16, dev)
        and _matrix(codes, n, 2560, torch.uint8, dev)
        and _matrix(scales, n, 80, torch.uint16, dev)
        and getattr(hidden, "_ppu_mhc_routed_mxfp4", None) is None
        and getattr(hidden, "_ppu_mhc_shared_token_fp8", None) is None
    ):
        return False
    tag = getattr(hidden, "_mega_moe_input_in_buffer", None)
    if not (
        isinstance(tag, tuple) and len(tag) == 2 and type(tag[1]) is int and tag[1] == n
    ):
        return False
    buf = tag[0]
    q = getattr(buf, "x", None)
    sf = getattr(buf, "x_sf", None)
    if not (
        getattr(buf, "num_max_tokens_per_rank", 0) >= n
        and isinstance(q, torch.Tensor)
        and q.device == dev
        and q.ndim == 2
        and q.shape[0] >= n
        and q.shape[1] == 2560
        and q.stride() == (2560, 1)
        and q.dtype == torch.uint8
        and isinstance(sf, torch.Tensor)
        and sf.device == dev
        and sf.ndim == 4
        and min(sf.shape[:2]) > 0
        and sf.shape[2] >= n
        and (sf.dtype, sf.shape[3]) in ((torch.uint8, 160), (torch.uint16, 80))
        and sf.stride()[2:] == (sf.shape[3], 1)
        and q.data_ptr() == codes.data_ptr()
        and sf.data_ptr() == scales.data_ptr()
    ):
        return False
    spans = sorted(
        (t.data_ptr(), t.data_ptr() + size * n)
        for t, size in ((hidden, 10240), (codes, 2560), (scales, 160))
    )
    return spans[0][1] <= spans[1][0] and spans[1][1] <= spans[2][0]


def guarded_shared_mxfp4(hidden, codes, scales):
    """Return private buffers or None before launch. Caller owns stream ordering."""
    if (
        torch.is_grad_enabled()
        or not is_sail()
        or not torch.cuda.is_initialized()
        or torch.compiler.is_compiling()
        or torch.cuda.is_current_stream_capturing()
        or not _is_tagged_input(hidden, codes, scales)
        or torch.cuda.current_device() != hidden.device.index
        or get_device_sm() != 89
    ):
        return None
    n = hidden.shape[0]
    # Never repair the routed SymmBuffer in place. Keep both private tensors
    # alive on the consumer stream until the last read is enqueued.
    out_codes = hidden.new_empty((n, 2560), dtype=torch.uint8)
    out_scales = hidden.new_empty((80, n), dtype=torch.uint16)
    _guarded_snapshot[(n // 32, 40)](
        out_codes,
        *out_codes.stride(),
        out_scales,
        *out_scales.stride(),
        hidden,
        *hidden.stride(),
        n,
        5120,
        5120,
        codes,
        scales,
        num_warps=4,
    )
    return SharedMxfp4Input(out_codes, out_scales.t())
