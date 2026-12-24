"""Guarded DeepGEMM Wv/O projection for local PPU attention."""

import torch

from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import is_sail


class ProjectedOutput:
    """The local projection already includes wo_b."""

    def __init__(self, tensor):
        self.tensor = tensor


def _operands_match(operands, device):
    return all(
        t.shape == shape
        and t.dtype == dtype
        and t.device == device
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
        for t, shape, dtype in operands
    )


def prepare_projection(attn, device, a, sa):
    """Reject unavailable Wv/O before its caller computes an FP8 context."""
    if (
        not is_sail()
        or get_platform().device_sm != 89
        or attn.attn_tp_size != 1
        or device.type != "cuda"
    ):
        return None

    b0 = attn.wo_b
    sb = getattr(b0, "weight_scale", None)
    if (
        getattr(b0, "input_scale", None) is not None
        or getattr(b0, "bias", None) is not None
        or sb is None
        or sb.numel() != 5120
        or not sb.is_contiguous()
    ):
        return None
    b = b0.weight.t() if b0.weight.shape == (8192, 5120) else b0.weight
    sb = sb.view(5120, 1)

    fp8, f32 = torch.float8_e4m3fn, torch.float32
    operands = (
        (a, (8, 1024, 4096), fp8),
        (sa, (8, 1024, 1), f32),
        (b, (5120, 8192), fp8),
        (sb, (5120, 1), f32),
    )
    if not _operands_match(operands, device):
        return None

    try:
        import deep_gemm
    except ImportError:
        return None

    fuse = getattr(getattr(deep_gemm, "experimental", None), "v41f_wv_o_proj", None)
    if not callable(fuse):
        return None
    return fuse, (a, sa), (b, sb)


def run_wv_o(fuse, inputs, wv, o, y):
    # Older wheels and the general plan use int32 offsets into [M, 8192].
    # Bound their launches without copying the context or its per-head scales.
    limit = (2**31 - 1) // 8192
    if y.shape[0] <= limit:
        fuse(inputs, wv, o, y)
        return

    x, sx = inputs
    start = 0
    while y.shape[0] - start > limit:
        # Four 49152-row workspaces leave at least 64K rows for the last call.
        end = start + 4 * 49152
        fuse((x[start:end], sx[start:end]), wv, o, y[start:end])
        start = end
    fuse((x[start:], sx[start:]), wv, o, y[start:])


def project_prepared(x, sx, projection):
    if x.ndim != 3 or not x.is_cuda or x.shape[0] == 0:
        return None
    m = x.shape[0]
    if sx.shape == (m, 8):
        sx = sx.unsqueeze(-1)
    if not _operands_match(
        ((x, (m, 8, 4096), torch.float8_e4m3fn), (sx, (m, 8, 1), torch.float32)),
        x.device,
    ):
        return None
    fuse, wv, o = projection
    y = x.new_empty((m, 5120), dtype=torch.bfloat16)
    run_wv_o(fuse, (x, sx), wv, o, y)
    return ProjectedOutput(y)


def try_project(attn, x, sx, a, sa):
    projection = prepare_projection(attn, x.device, a, sa)
    return None if projection is None else project_prepared(x, sx, projection)
