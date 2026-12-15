"""Opt-in FP8 Wv/O for DSpark Draft, with a separate BF16 fallback."""

import torch
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.layers.ppu_dsv41_output_projection import try_deepgemm_project


def retain_draft_wv(attn, weight, scale):
    """Keep the checkpoint codes, not a requantized BF16 weight."""
    if (
        weight.shape != (8192, 4096)
        or weight.dtype != torch.float8_e4m3fn
        or scale.shape != (8192, 1)
        or scale.dtype != torch.float32
    ):
        return False
    device = attn.wo_a.weight.device
    if attn.draft_wv_fp8 is None:
        # Own storage: the checkpoint loader can recycle its input tensors.
        attn.draft_wv_fp8 = (
            weight.to(device, copy=True).contiguous().view(8, 1024, 4096)
        )
        attn.draft_wv_scale = scale.to(device, copy=True).contiguous().view(8, 1024, 1)
    else:
        # Existing captured graphs must continue reading the same addresses.
        attn.draft_wv_fp8.copy_(weight.reshape(8, 1024, 4096))
        attn.draft_wv_scale.copy_(scale.reshape(8, 1024, 1))
    return True


def try_draft_wv_o(attn, context):
    """Use the Draft's post-inverse-RoPE BF16 context without changing its fallback."""
    if (
        attn.draft_wv_fp8 is None
        or context.dtype != torch.bfloat16
        or not context.is_cuda
        or not context.is_contiguous()
        or context.ndim != 3
        or context.shape[1:] != (8, 4096)
        or not 0 < context.shape[0] <= 262143
    ):
        return None
    m = context.shape[0]
    x, sx = sglang_per_token_quant_fp8(context.view(m * 8, 4096))
    projected = try_deepgemm_project(
        attn,
        x.view(m, 8, 4096),
        sx.view(m, 8, 1),
        attn.draft_wv_fp8,
        attn.draft_wv_scale,
    )
    return None if projected is None else projected.tensor
