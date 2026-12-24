"""Packet Q-B for Target Verify and indexed Prefill with a 512-byte SWA store."""

import logging

import torch

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_v4_mhc as mhc

logger = logging.getLogger(__name__)

_MAIN_Q = 32768
_INDEX_Q = 4096
_LORA = 1280


def supports_packet_qkv(mode, rows, ratio):
    if mode.is_target_verify():
        return rows in (128, 256, 512)
    # Only the indexed packet projection has a tuned long-prefill path.
    return mode == ForwardMode.EXTEND and rows >= 4096 and ratio in (1, 2)


def _channel_weight(attn, linear, rows, cols):
    if not isinstance(linear.quant_method, W8A8Fp8LinearMethod):
        return None
    return attn._v41f_channel_weight(linear, rows, cols)


def prepare_packet_qkv(attn):
    """Run after the existing Q-B packet preparation, before graph capture."""
    if not (
        attn.is_dsv41
        and attn.fuse_wqa_wkv
        and attn.mega_wq_b_permuted
        and not attn.q_head_norm
        and attn.attn_tp_size == 1
        and attn.n_local_heads == 64
        and attn.compress_ratio in (0, 1, 2)
        and getattr(attn.wq_b, "mega_q_b_project", None) is not None
    ):
        return

    import deep_gemm

    api = getattr(
        getattr(deep_gemm, "experimental", None),
        "v41f_qkv_lora_uniform_fp8_packet_q_b",
        None,
    )
    if not callable(api):
        return
    qkv = _channel_weight(attn, attn.wqkv_a, 1792, 5120)
    main = _channel_weight(attn, attn.wq_b, _MAIN_Q, _LORA)
    if qkv is None or main is None:
        return
    qb = main
    indexer = attn.indexer
    if indexer is not None:
        if (
            attn.compress_ratio not in (1, 2)
            or getattr(indexer, "use_int8", True)
            or (indexer.n_local_heads, indexer.n_heads, indexer.index_head_dim)
            != (32, 32, 128)
        ):
            return
        tail = _channel_weight(attn, indexer.wq_b, _INDEX_Q, _LORA)
        if tail is None:
            return
        previous = getattr(attn, "_packet_qkv_weights", None)
        if previous is not None:
            qb = previous[2]
            for dst, head, index in zip(qb, main, tail):
                dst[:_MAIN_Q].copy_(head)
                dst[_MAIN_Q:].copy_(index)
        else:
            # Packet order only applies to main Q; the Indexer tail is in
            # natural order. Never rebind the shared #753/#862 weights.
            qb = (
                torch.cat((main[0].view(torch.uint8), tail[0].view(torch.uint8))).view(
                    torch.float8_e4m3fn
                ),
                torch.cat((main[1], tail[1])),
            )
    attn._packet_qkv_weights = (api, qkv, qb)


def try_project_packet_qkv(attn, x, x_quant, batch, backend, pool):
    if x.ndim != 2:
        return None
    rows = x.shape[0]
    mode = batch.forward_mode
    weights = getattr(attn, "_packet_qkv_weights", None)
    get_plan = getattr(backend, "q_projection_plan", None)
    if (
        weights is None
        or get_plan is None
        or not supports_packet_qkv(mode, rows, attn.compress_ratio)
        or (not mode.is_target_verify() and attn.indexer is None)
        or not pool.uniform_fp8
        or pool.request_window is not None
        or getattr(backend, "pre_kv_store_hook", None) is not None
        or x.dtype != torch.bfloat16
        or x.shape[1] != 5120
        or not x.is_contiguous()
    ):
        return None

    plan = get_plan(batch, attn.layer_id, attn.compress_ratio, rows, fused_qkv=True)
    if plan is None:
        return None
    positions, q_dtype = plan
    if positions.device != x.device:
        return None

    api, qkv, qb = weights
    q_norm, kv_norm = attn.q_norm.weight, attn.kv_norm.weight
    cos_sin = attn.mega_cos_sin_cache
    if (
        cos_sin is None
        or cos_sin.ndim != 2
        or cos_sin.shape[1] != 64
        or cos_sin.dtype != torch.float32
        or q_norm.shape != (_LORA,)
        or kv_norm.shape != (512,)
        or q_norm.dtype != torch.bfloat16
        or kv_norm.dtype != torch.bfloat16
        or any(
            t.device != x.device or not t.is_contiguous() or t.data_ptr() % 16
            for t in (*qkv, *qb, q_norm, kv_norm, cos_sin)
        )
    ):
        return None

    cache = pool.get_swa_raw_buffer(attn.layer_id)
    page_size = pool.get_swa_key_page_size()
    if (
        cache.ndim != 2
        or cache.dtype != torch.float8_e4m3fn
        or cache.shape[1] != page_size * 512
        or not cache.is_contiguous()
        or cache.device != x.device
    ):
        return None
    if x_quant is not None:
        if not (
            isinstance(x_quant, getattr(mhc, "HcTokenFP8Input", ()))
            and x_quant.output_dtype == torch.bfloat16
            and x_quant.values.shape == x.shape
            and x_quant.values.dtype == torch.float8_e4m3fn
            and x_quant.scale.shape == (rows, 1)
            and x_quant.scale.dtype == torch.float32
            and all(
                t.device == x.device and t.is_contiguous() and t.data_ptr() % 16 == 0
                for t in (x_quant.values, x_quant.scale)
            )
        ):
            return None
        inputs = x_quant.values, x_quant.scale
    else:
        inputs = None

    slots = backend.get_swa_out_cache_loc(batch)
    if (
        slots.shape != (rows,)
        or slots.dtype not in (torch.int32, torch.int64)
        or not slots.is_contiguous()
        or slots.device != x.device
    ):
        return None
    pool.wait_layer_transfer(attn.layer_id)
    if inputs is None:
        inputs = sglang_per_token_quant_fp8(x)
    q = x.new_empty((rows, _MAIN_Q), dtype=q_dtype)
    index_q = x.new_empty((rows, _INDEX_Q)) if attn.indexer is not None else None
    api(
        inputs,
        qkv,
        qb,
        q_norm,  # The uniform-FP8 ABI consumes the original norm weight.
        kv_norm,
        positions,
        cos_sin,
        slots.to(torch.int32),
        q,
        cache.view(-1, page_size, 1, 512),
        attn.eps,
        skip_slot_zero=True,
        **({"index_q": index_q} if index_q is not None else {}),
    )
    log_flag = (
        "_fused_qkv_q8_logged"
        if mode.is_target_verify()
        else "_fused_qkv_q8_prefill_logged"
    )
    if not getattr(backend, log_flag, False):
        logger.info(
            "DSV41_FUSED_QKV_%s_HIT rows=%d layer=%d",
            "Q8" if q_dtype == torch.float8_e4m3fn else "BF16",
            rows,
            attn.layer_id,
        )
        setattr(backend, log_flag, True)
    return q.view(rows, 64, 512), index_q
