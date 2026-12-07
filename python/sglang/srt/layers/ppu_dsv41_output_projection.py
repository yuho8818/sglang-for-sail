"""DSV4.1 PPU output projection state and guarded opt-in dispatch."""

import torch
import triton

from sglang.kernels.ops.gemm.ppu_dsv41_output_projection import project
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import is_sail


def workspace(x, a, b, packed=None):
    m, g, k = x.shape
    _, r, _ = a.shape
    h = b.shape[0]
    p = 128
    split = 3

    def alloc(shape, dtype):
        return torch.empty(shape, device=x.device, dtype=dtype)

    if packed is None:
        ap = a.reshape(g, r, k // 64, 64).permute(0, 2, 1, 3).contiguous()
        bp = b.reshape(h, g * r // 128, 128).permute(1, 0, 2).contiguous()
        ap._source = (a.data_ptr(), a._version)
        bp._source = (b.data_ptr(), b._version)
    else:
        ap, bp = packed
    return (
        alloc((m, h), torch.bfloat16),
        alloc((m, g * r), x.dtype),
        alloc((m, 1), torch.float32),
        torch.zeros(p + 2, device=x.device, dtype=torch.int32),
        alloc((split, m, h), torch.float32),
        ap,
        bp,
        alloc((m, g * r), torch.bfloat16),
        alloc((g * r // 64, m), torch.float32),
        torch.zeros(
            (triton.cdiv(m, 32) * triton.cdiv(h, 128),),
            device=x.device,
            dtype=torch.int32,
        ),
    )


class ProjectedOutput:
    """Marker consumed only by the local attention-TP=1 wo_b boundary."""

    def __init__(self, tensor):
        self.tensor = tensor


def try_deepgemm_project(attn, x, sx, a, sa):
    """Select DeepGEMM's opt-in Wv/O path without changing the weight layout."""
    if (
        not is_sail()
        or get_platform().device_sm != 89
        or attn.attn_tp_size != 1
        or x.ndim != 3
    ):
        return None
    m = x.shape[0]
    if not 0 < m <= 262143:
        return None

    # W8A8 FP8 stores a K,N view. Undo the metadata transpose without a copy.
    b0 = attn.wo_b
    sb = getattr(b0, "weight_scale", None)
    if (
        getattr(b0, "input_scale", None) is not None
        or getattr(b0, "bias", None) is not None
        or sb is None
        or sb.numel() != 5120
    ):
        return None
    b = b0.weight.t() if b0.weight.shape == (8192, 5120) else b0.weight
    if sx.shape == (m, 8):
        sx = sx.unsqueeze(-1)
    if not sb.is_contiguous():
        return None
    sb = sb.view(5120, 1)

    fp8 = torch.float8_e4m3fn
    f32 = torch.float32
    operands = (
        (x, (m, 8, 4096), fp8),
        (sx, (m, 8, 1), f32),
        (a, (8, 1024, 4096), fp8),
        (sa, (8, 1024, 1), f32),
        (b, (5120, 8192), fp8),
        (sb, (5120, 1), f32),
    )
    if not x.is_cuda or any(
        t.shape != shape
        or t.dtype != dtype
        or t.device != x.device
        or not t.is_contiguous()
        or t.data_ptr() % 16
        for t, shape, dtype in operands
    ):
        return None

    import deep_gemm

    fuse = getattr(getattr(deep_gemm, "experimental", None), "v41f_wv_o_proj", None)
    if fuse is None:
        return None
    y = x.new_empty((m, 5120), dtype=torch.bfloat16)
    fuse((x, sx), (a, sa), (b, sb), y)
    return ProjectedOutput(y)


def try_project(attn, x, sx, a, sa):
    """Isolated small-row experiment; preserve the original path otherwise."""
    if not is_sail() or not envs.SGLANG_OPT_PPU_DSV41_FUSED_OUTPUT_PROJECTION.get():
        return None
    if x.ndim != 3 or a.ndim != 3:
        return None
    m, g, k = x.shape
    if attn.attn_tp_size != 1 or not (1 <= m <= 32) or (g, k) != (8, 4096):
        return None
    if tuple(a.shape) != (8, 1024, 4096) or sa.numel() != 8192 or sx.numel() != m * g:
        return None
    if (
        x.dtype != torch.float8_e4m3fn
        or a.dtype != x.dtype
        or sx.dtype != torch.float32
        or sa.dtype != torch.float32
    ):
        return None
    b0 = attn.wo_b.weight
    sb0 = getattr(attn.wo_b, "weight_scale", None)
    if (
        b0.dtype != torch.float8_e4m3fn
        or tuple(b0.shape) != (8192, 5120)
        or sb0 is None
        or sb0.dtype != torch.float32
        or sb0.numel() != 5120
        or getattr(attn.wo_b, "input_scale", None) is not None
        or getattr(attn.wo_b, "bias", None) is not None
    ):
        return None
    b, sb = b0.t(), sb0.reshape(-1)
    sa, sx = sa.reshape(g, 1024), sx.reshape(m, g)
    if not all(t.is_contiguous() for t in (x, sx, a, sa, b, sb)):
        return None
    # Packed weights require version counters to detect in-place updates.
    if any(t.is_inference() for t in (a, sa, b, sb)):
        return None
    identity = (
        a.data_ptr(),
        a._version,
        b.data_ptr(),
        b._version,
        sa.data_ptr(),
        sa._version,
        sb.data_ptr(),
        sb._version,
    )
    cache = getattr(attn, "_ppu_fused_wo_cache", None)
    if cache is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up fused wo weights before graph capture")
        cache = {"identity": identity, "packed": None, "workspaces": {}}
        attn._ppu_fused_wo_cache = cache
    if identity != cache["identity"]:
        raise RuntimeError("Fused wo experiment does not support online weight reload")
    key = (torch.cuda.current_stream().cuda_stream, m)
    if key not in cache["workspaces"]:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up fused wo shape on its capture stream")
        work = workspace(x, a, b, cache["packed"])
        cache["packed"] = (work[5], work[6])
        cache["workspaces"][key] = work
    return ProjectedOutput(project(x, sx, a, sa, b, sb, cache["workspaces"][key]))
