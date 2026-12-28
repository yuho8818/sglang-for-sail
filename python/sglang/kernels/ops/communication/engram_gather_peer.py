"""Triton gather of DeepSeek-V4.1 engram rows from the rank that owns each row.

Every rank's shard (local, or a peer mapping over NVLink) is addressed through
pre-biased base pointers, so one kernel reads a row wherever it lives. Rows are
dequantized as in ``embeddings.engram_gather``.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.embeddings.engram_gather import (
    _E8M0_ZERO,
    _dequant_rows,
    _e4m3fn_to_float,
)
from sglang.srt.utils.device import get_device_sm, is_sail


@triton.jit
def _engram_gather_peer_kernel(
    ids_ptr,
    ids_stride,
    out_ptr,
    w_bias_ptr,
    s_bias_ptr,
    starts_ptr,
    n_cols,
    DIM: tl.constexpr,
    BLK: tl.constexpr,
    ROWS: tl.constexpr,
    LOG2_WORLD: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
    MXFP4: tl.constexpr,
    DECODE_E4M3_BYTES: tl.constexpr,
    ALIGNED_FP8: tl.constexpr,
    STATIC_STARTS: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    col_ok = cols < n_cols
    idx = tl.load(ids_ptr + tok * ids_stride + cols, mask=col_ok, other=0).to(tl.int64)
    # Owner = the last shard whose first row is <= idx; starts is padded to a
    # power of two with int64 max, so the search never runs past a real shard.
    owner = tl.zeros([ROWS], dtype=tl.int32)
    if ALIGNED_FP8 and LOG2_WORLD == 3 and STATIC_STARTS is not None:
        # Each boundary read is independent of the other six.
        for r in tl.static_range(1, 8):
            owner += (idx >= STATIC_STARTS[r]).to(tl.int32)
    else:
        for step in tl.static_range(LOG2_WORLD):
            probe = owner + (1 << (LOG2_WORLD - 1 - step))
            start = tl.load(starts_ptr + probe)
            owner = tl.where(start <= idx, probe, owner)
    # Bases are pre-biased by each shard's first row, so a global id indexes them.
    offs = tl.arange(0, DIM)
    mask = col_ok[:, None]
    if ALIGNED_FP8:
        # The caller checked every shard base and the grid has no partial rows.
        w_base = tl.load(w_bias_ptr + owner)[:, None]
        ptrs = w_base.to(tl.pointer_type(tl.uint8)) + idx[:, None] * DIM + offs[None, :]
        ptrs = tl.max_contiguous(tl.multiple_of(ptrs, (1, 16)), (1, 16))
        raw = tl.load(ptrs)
        if DECODE_E4M3_BYTES:
            vals = _e4m3fn_to_float(raw)
        else:
            vals = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        scales = tl.load(s_bias_ptr + owner)[:, None].to(tl.pointer_type(tl.uint8))
        sf_cols = tl.arange(0, DIM // BLK)
        sf_ptrs = scales + idx[:, None] * (DIM // BLK) + sf_cols[None, :]
        exps = tl.load(sf_ptrs).to(tl.int32)
        scale = (exps << 23).to(tl.float32, bitcast=True)
        scale = tl.where(exps == 0, E8M0_ZERO, scale)
        scale = tl.where(exps == 255, float("nan"), scale)
        out = tl.reshape(tl.reshape(vals, (ROWS, DIM // BLK, BLK)) * scale[:, :, None], (ROWS, DIM))
    else:
        out = _dequant_rows(
            tl.load(w_bias_ptr + owner)[:, None],
            tl.load(s_bias_ptr + owner)[:, None],
            idx[:, None],
            offs[None, :],
            mask,
            DIM,
            BLK,
            E8M0_ZERO,
            MXFP4,
            DECODE_E4M3_BYTES,
        )
    # -0 becomes +0, as the zero-fill + sum of the sharded lookup leaves it, so the
    # two lookups agree bit for bit.
    out = tl.where(out == 0.0, 0.0, out)
    dst = out_ptr + (tok * n_cols + cols)[:, None].to(tl.int64) * DIM + offs[None, :]
    tl.store(dst, out.to(tl.bfloat16), mask=mask)


def engram_gather_peer(
    ids: torch.Tensor,
    out: torch.Tensor,
    w_bias: torch.Tensor,
    s_bias: torch.Tensor,
    starts: torch.Tensor,
    dim: int,
    block_size: int,
    mxfp4: bool = False,
    *,
    aligned_payload: bool = False,
    static_starts=None,
) -> torch.Tensor:
    """Gather ``ids`` ([T, C] int, unit column stride) into ``out`` ([T, C, dim]
    bf16, contiguous), reading each id from the shard that owns it.

    ``starts`` ([P] int64, P a power of two) holds each shard's first global row,
    padded with int64 max; ``w_bias`` / ``s_bias`` ([P] int64) are each shard's
    row / e8m0 scale base address minus its first row's offset, so any rank's
    shard (local or a peer mapping over NVLink) is addressed by the global id.
    Rows are fp8 e4m3, or with ``mxfp4`` E2M1 pairs as in ``engram_gather``.
    """
    # aligned_payload certifies that all pre-biased weight pointers are 16-byte aligned.
    assert ids.dim() == 2 and ids.stride(1) == 1, (ids.shape, ids.stride())
    assert ids.dtype in (torch.int32, torch.int64)
    assert out.is_contiguous() and out.dtype == torch.bfloat16
    assert out.shape == (*ids.shape, dim), (out.shape, ids.shape)
    world = starts.numel()
    assert world & (world - 1) == 0, world
    t, c = ids.shape
    if t and c:
        rows = 8
        _engram_gather_peer_kernel[(t, triton.cdiv(c, rows))](
            ids,
            ids.stride(0),
            out,
            w_bias,
            s_bias,
            starts,
            c,
            DIM=dim,
            BLK=block_size,
            ROWS=rows,
            LOG2_WORLD=world.bit_length() - 1,
            E8M0_ZERO=_E8M0_ZERO,
            MXFP4=mxfp4,
            DECODE_E4M3_BYTES=is_sail() and get_device_sm() < 89,
            STATIC_STARTS=static_starts,
            ALIGNED_FP8=(
                aligned_payload
                and not mxfp4
                and dim == 256
                and block_size == 32
                and c % rows == 0
                and is_sail()
            ),
            num_warps=4,
        )
    return out


@triton.jit
def _engram_gather_peer_fp8_24x256_kernel(
    ids_ptr,
    ids_stride,
    q_ptr,
    sf_out_ptr,
    w_bias_ptr,
    s_bias_ptr,
    DIM: tl.constexpr,
    BLK: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
    STATIC_STARTS: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, DIM)
    sf_cols = tl.arange(0, DIM // BLK)

    # Chunk 0: cols 0..7
    c0 = tl.arange(0, 8)
    idx0 = tl.load(ids_ptr + tok * ids_stride + c0).to(tl.int64)
    own0 = tl.zeros([8], dtype=tl.int32)
    for r in tl.static_range(1, 8):
        own0 += (idx0 >= STATIC_STARTS[r]).to(tl.int32)
    wb0 = tl.load(w_bias_ptr + own0)[:, None]
    p0 = tl.max_contiguous(
        tl.multiple_of(wb0.to(tl.pointer_type(tl.uint8)) + idx0[:, None] * DIM + offs[None, :], (1, 16)),
        (1, 16),
    )
    r0 = tl.load(p0, eviction_policy="evict_first")
    v0 = r0.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sb0 = tl.load(s_bias_ptr + own0)[:, None].to(tl.pointer_type(tl.uint8))
    sp0 = tl.max_contiguous(
        tl.multiple_of(sb0 + idx0[:, None] * (DIM // BLK) + sf_cols[None, :], (1, 8)),
        (1, 8),
    )
    e0 = tl.load(sp0, eviction_policy="evict_first").to(tl.int32)
    sc0 = tl.where(e0 == 255, float("nan"), tl.where(e0 == 0, E8M0_ZERO, (e0 << 23).to(tl.float32, bitcast=True)))
    o0 = tl.reshape(tl.reshape(v0, (8, DIM // BLK, BLK)) * sc0[:, :, None], (8, DIM))
    o0 = tl.where(o0 == 0.0, 0.0, o0).to(tl.bfloat16)

    # Chunk 1: cols 8..15
    c1 = 8 + tl.arange(0, 8)
    idx1 = tl.load(ids_ptr + tok * ids_stride + c1).to(tl.int64)
    own1 = tl.zeros([8], dtype=tl.int32)
    for r in tl.static_range(1, 8):
        own1 += (idx1 >= STATIC_STARTS[r]).to(tl.int32)
    wb1 = tl.load(w_bias_ptr + own1)[:, None]
    p1 = tl.max_contiguous(
        tl.multiple_of(wb1.to(tl.pointer_type(tl.uint8)) + idx1[:, None] * DIM + offs[None, :], (1, 16)),
        (1, 16),
    )
    r1 = tl.load(p1, eviction_policy="evict_first")
    v1 = r1.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sb1 = tl.load(s_bias_ptr + own1)[:, None].to(tl.pointer_type(tl.uint8))
    sp1 = tl.max_contiguous(
        tl.multiple_of(sb1 + idx1[:, None] * (DIM // BLK) + sf_cols[None, :], (1, 8)),
        (1, 8),
    )
    e1 = tl.load(sp1, eviction_policy="evict_first").to(tl.int32)
    sc1 = tl.where(e1 == 255, float("nan"), tl.where(e1 == 0, E8M0_ZERO, (e1 << 23).to(tl.float32, bitcast=True)))
    o1 = tl.reshape(tl.reshape(v1, (8, DIM // BLK, BLK)) * sc1[:, :, None], (8, DIM))
    o1 = tl.where(o1 == 0.0, 0.0, o1).to(tl.bfloat16)

    # Chunk 2: cols 16..23
    c2 = 16 + tl.arange(0, 8)
    idx2 = tl.load(ids_ptr + tok * ids_stride + c2).to(tl.int64)
    own2 = tl.zeros([8], dtype=tl.int32)
    for r in tl.static_range(1, 8):
        own2 += (idx2 >= STATIC_STARTS[r]).to(tl.int32)
    wb2 = tl.load(w_bias_ptr + own2)[:, None]
    p2 = tl.max_contiguous(
        tl.multiple_of(wb2.to(tl.pointer_type(tl.uint8)) + idx2[:, None] * DIM + offs[None, :], (1, 16)),
        (1, 16),
    )
    r2 = tl.load(p2, eviction_policy="evict_first")
    v2 = r2.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sb2 = tl.load(s_bias_ptr + own2)[:, None].to(tl.pointer_type(tl.uint8))
    sp2 = tl.max_contiguous(
        tl.multiple_of(sb2 + idx2[:, None] * (DIM // BLK) + sf_cols[None, :], (1, 8)),
        (1, 8),
    )
    e2 = tl.load(sp2, eviction_policy="evict_first").to(tl.int32)
    sc2 = tl.where(e2 == 255, float("nan"), tl.where(e2 == 0, E8M0_ZERO, (e2 << 23).to(tl.float32, bitcast=True)))
    o2 = tl.reshape(tl.reshape(v2, (8, DIM // BLK, BLK)) * sc2[:, :, None], (8, DIM))
    o2 = tl.where(o2 == 0.0, 0.0, o2).to(tl.bfloat16)

    f0, f1, f2 = o0.to(tl.float32), o1.to(tl.float32), o2.to(tl.float32)
    amax = tl.maximum(
        tl.max(tl.abs(f0)), tl.maximum(tl.max(tl.abs(f1)), tl.max(tl.abs(f2)))
    )
    scale = amax / 448.0
    inv_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)

    base_q = q_ptr + tok * (24 * DIM)
    tl.store(base_q + c0[:, None] * DIM + offs[None, :], tl.clamp(f0 * inv_scale, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(base_q + c1[:, None] * DIM + offs[None, :], tl.clamp(f1 * inv_scale, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(base_q + c2[:, None] * DIM + offs[None, :], tl.clamp(f2 * inv_scale, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(sf_out_ptr + tok, scale)


def engram_gather_peer_fp8(
    ids: torch.Tensor,
    w_bias: torch.Tensor,
    s_bias: torch.Tensor,
    static_starts,
    dim: int = 256,
    block_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n_cols = ids.shape
    assert n_cols == 24 and dim == 256 and block_size == 32
    q = torch.empty((m, n_cols * dim), dtype=torch.float8_e4m3fn, device=ids.device)
    sf = torch.empty((m, 1), dtype=torch.float32, device=ids.device)
    if m == 0:
        return q, sf
    _engram_gather_peer_fp8_24x256_kernel[(m,)](
        ids,
        ids.stride(0),
        q,
        sf,
        w_bias,
        s_bias,
        DIM=dim,
        BLK=block_size,
        E8M0_ZERO=_E8M0_ZERO,
        STATIC_STARTS=static_starts,
        num_warps=4,
    )
    return q, sf
