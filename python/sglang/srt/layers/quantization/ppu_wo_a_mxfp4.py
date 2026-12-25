"""Quantize wo_a context directly into a group-major MXFP4 GEMM input."""

import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_context(
    context, scales, packed, exponents, group_rows, indices,
    TOKENS: tl.constexpr, GROUPS: tl.constexpr, WIDTH: tl.constexpr,
    STRIDE_T: tl.constexpr, STRIDE_G: tl.constexpr, STRIDE_D: tl.constexpr,
    SCALE_T: tl.constexpr, SCALE_G: tl.constexpr, FROM_MEGA: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, PACK_WO_B: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    col = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    group = tl.program_id(2)
    if FROM_MEGA:
        # Convert head-major output columns into the MegaAttention input order.
        source_col = ((col // 32) % 16 * 8 + col // 512) * 32 + col % 32
    else:
        source_col = col
    src = token[:, None] * STRIDE_T + group * STRIDE_G + source_col[None, :] * STRIDE_D
    raw = tl.load(context + src, token[:, None] < TOKENS, other=0)
    if FROM_MEGA:
        value = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        scale = tl.load(scales + token * SCALE_T + group * SCALE_G, token < TOKENS, other=0)
        value = (value * scale[:, None]).to(tl.bfloat16).to(tl.float32)

    else:
        value = raw.to(tl.float32)

    blocked = value.reshape(BLOCK_M, BLOCK_K // 32, 32)
    amax = tl.maximum(tl.max(tl.abs(blocked), 2, keep_dims=True), 1.0e-10)
    exponent = ((amax / 6.0).to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    inv_scale = 1.0 / exponent.to(tl.float32, bitcast=True)
    values = (blocked * inv_scale).reshape(BLOCK_M, BLOCK_K // 2, 2)
    lo, hi = tl.split(values)
    if FROM_MEGA and TOKENS == 256 and GROUPS == 8 and not PACK_WO_B:
        codes = tl.inline_asm_elementwise(
            """
            {
                .reg .b8 a, b, c, d;
                cvt.rn.satfinite.e2m1x2.f32 a, $1, $5;
                cvt.rn.satfinite.e2m1x2.f32 b, $2, $6;
                cvt.rn.satfinite.e2m1x2.f32 c, $3, $7;
                cvt.rn.satfinite.e2m1x2.f32 d, $4, $8;
                mov.b32 $0, {a, b, c, d};
            }
            """,
            constraints="=r,f,f,f,f,f,f,f,f",
            args=[hi, lo],
            dtype=tl.uint8,
            is_pure=True,
            pack=4,
        )
    else:
        codes = tl.inline_asm_elementwise(
            """
            {
                .reg .b8 r;
                cvt.rn.satfinite.e2m1x2.f32 r, $1, $2;
                mov.b32 $0, {r, r, r, r};
            }
            """,
            constraints="=r,f,f",
            args=[hi, lo],
            dtype=tl.uint8,
            is_pure=True,
            pack=1,
        )
    scale_lo, scale_hi = tl.split(exponent.reshape(BLOCK_M, BLOCK_K // 64, 2))
    exp_codes = ((scale_lo >> 23) | ((scale_hi >> 23) << 8)).to(tl.uint16)
    q_col = tl.program_id(1) * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
    s_col = tl.program_id(1) * (BLOCK_K // 64) + tl.arange(0, BLOCK_K // 64)
    if PACK_WO_B:
        # Each token's eight groups are consecutive in the logical wo_b K axis.
        q_offset = token[:, None] * (GROUPS * WIDTH // 2) + group * (WIDTH // 2) + q_col[None, :]
        s_offset = (group * (WIDTH // 64) + s_col[None, :]) * TOKENS + token[:, None]
    else:
        row = group * TOKENS + token
        q_offset = row[:, None] * (WIDTH // 2) + q_col[None, :]
        s_offset = s_col[None, :] * (TOKENS * GROUPS) + row[:, None]
        if tl.program_id(1) == 0:
            tl.store(indices + row, group, token < TOKENS)
            if tl.program_id(0) == 0:
                tl.store(group_rows + group, TOKENS)
    tl.store(packed + q_offset, codes, token[:, None] < TOKENS)
    tl.store(exponents + s_offset, exp_codes, token[:, None] < TOKENS)


def quantize_wo_a_context(context, mega_scale=None):
    """Input is [tokens, groups, 4096]. MegaAttention input is tile-major E4M3."""
    tokens, groups, width = context.shape
    assert width == 4096
    codes = context.new_empty((groups * tokens, width // 2), dtype=torch.uint8)
    scales = context.new_empty((width // 64, groups * tokens), dtype=torch.uint16)
    row_counts = context.new_empty((groups,), dtype=torch.int32)
    indices = context.new_empty((groups * tokens,), dtype=torch.int32)
    if tokens:
        scale_t, scale_g = (0, 0) if mega_scale is None else mega_scale.stride()[:2]
        block_m, block_k = (8, 512) if mega_scale is not None and tokens == 256 and groups == 8 else (32, 128)
        _quantize_context[(triton.cdiv(tokens, block_m), width // block_k, groups)](
            context if mega_scale is None else context.view(torch.uint8),
            context if mega_scale is None else mega_scale,
            codes, scales, row_counts, indices, tokens, groups, width,
            *context.stride(), scale_t, scale_g, mega_scale is not None,
            BLOCK_M=block_m, BLOCK_K=block_k, PACK_WO_B=False, num_warps=4, enable_fp_fusion=False,
        )
    return codes, scales.t(), row_counts, indices


def quantize_wo_b_context(context):
    """Quantize a group-major BF16 wo_a output directly into token-major wo_b input."""
    tokens, groups, width = context.shape
    assert width == 1024 and context.dtype == torch.bfloat16
    codes = context.new_empty((tokens, groups * width // 2), dtype=torch.uint8)
    scales = context.new_empty((groups * width // 64, tokens), dtype=torch.uint16)
    if tokens:
        _quantize_context[(triton.cdiv(tokens, 32), width // 128, groups)](
            context, context, codes, scales, codes, codes, tokens, groups, width,
            *context.stride(), 0, 0, False, BLOCK_M=32, BLOCK_K=128, PACK_WO_B=True,
            num_warps=4, enable_fp_fusion=False,
        )
    return codes, scales.t()
