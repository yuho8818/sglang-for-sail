"""Copy the routed MegaMHC operand into an independent shared GEMM input."""
from typing import NamedTuple

import torch
import triton
import triton.language as tl


class SharedMxfp4Input(NamedTuple):
    codes: torch.Tensor
    scales: torch.Tensor


@triton.jit
def _copy_shared_mxfp4(
    codes, scales, copied_codes, transposed_scales,
    ROWS: tl.constexpr, CODE_COLS: tl.constexpr, SCALE_COLS: tl.constexpr,
    COPY_BLOCKS: tl.constexpr, COPY_SIZE: tl.constexpr, TILE: tl.constexpr,
):
    block = tl.program_id(0)
    if block < COPY_BLOCKS:
        index = block * COPY_SIZE + tl.arange(0, COPY_SIZE)
        packed = tl.load(codes + index, index < ROWS * CODE_COLS, other=0)
        tl.store(copied_codes + index, packed, index < ROWS * CODE_COLS)
    else:
        tile = block - COPY_BLOCKS
        row = tile // (SCALE_COLS // TILE) * TILE + tl.arange(0, TILE)
        col = tile % (SCALE_COLS // TILE) * TILE + tl.arange(0, TILE)
        exponents = tl.load(scales + row[:, None] * SCALE_COLS + col[None, :])
        tl.store(transposed_scales + col[None, :] * ROWS + row[:, None], exponents)


def copy_shared_mxfp4(codes, scales, *, copy_codes=True):
    rows, code_cols = codes.shape
    scale_cols = scales.shape[1]
    copied = torch.empty_like(codes) if copy_codes else codes
    transposed = scales.new_empty((scale_cols, rows))
    copy_size, tile = 1024, 16
    blocks = triton.cdiv(codes.numel(), copy_size) if copy_codes else 0
    _copy_shared_mxfp4[(blocks + rows * scale_cols // tile ** 2,)](
        codes, scales, copied, transposed, rows, code_cols, scale_cols,
        blocks, copy_size, tile, num_warps=4,
    )
    return SharedMxfp4Input(copied, transposed.t())
