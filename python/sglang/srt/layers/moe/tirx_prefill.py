"""Routed MXFP4 MegaMoE for uniform ordinary eager DSV4.1 EXTEND on M890P."""
import logging
from functools import lru_cache
from importlib import import_module

# The task descriptor carries a 16-bit within-expert row offset. A physical
# expert receives at most one row per source token after duplicate resolution.
# EP8 x 4096 also bounds all-gather scratch for single-node runs.
CHUNK_ROWS = 4096
MAX_STEP_ROWS = 65536


def uniform_extend_rows(info, extend_value):
    if info is None or info.shape[0] not in (4, 8):
        return 0
    modes = info[:, 5].tolist()
    if not all(mode == extend_value for mode in modes):
        return 0
    counts = info[:, 0].tolist()
    rows = counts[0]
    return rows if 0 < rows <= MAX_STEP_ROWS and all(n == rows for n in counts) else 0


def supported_model(moe, parallel, mma_type):
    ep = parallel.moe_ep_size
    return (
        ep in (4, 8)
        and parallel.attn_dp_size == parallel.tp_size == ep
        and parallel.attn_tp_size == parallel.attn_cp_size == parallel.moe_tp_size == 1
        and parallel.moe_ep_group.device_group.size() == ep
        and moe.is_deepseek_v4 and not moe.is_nextn
        and mma_type == "mxf4xmxf4"
        and moe.config.hidden_size == 5120
        and moe.config.moe_intermediate_size == 2304
        and moe.config.num_experts_per_tok == 6
        and getattr(moe.config, "n_routed_experts", None) == 384
        and moe.experts.num_experts == 416
        and moe.num_fused_shared_experts == 0
        and moe.mega_shared_l1_weights is None and moe.mega_shared_l2_weights is None
    )


def configure_layer(model, moe, parallel):
    # Read the actual target backbone's late-layer boundary, established during
    # construction. In bounded replay the same EXTEND ForwardBatch subsequently
    # carries compact request tails. A DP LM head may expose only local tail
    # counts, which cannot authorize a collective TIRx layout.
    backbone = getattr(model, "model", model)
    if not hasattr(backbone, "late_layer_start"):
        return None
    boundary = backbone.late_layer_start
    if boundary is not None and moe.layer_id >= boundary:
        if moe.layer_id == boundary:
            moe._tirx_native_tail_rows_seen = set()
        return None
    check_weights(moe.experts, parallel.moe_ep_size)
    return workspace(parallel.moe_ep_group.device_group)


def report_native_tail(moe, step_rows, rows, ep_rank):
    seen = getattr(moe, "_tirx_native_tail_rows_seen", None)
    if seen is not None and (step_rows, rows) not in seen:
        seen.add((step_rows, rows))
        logging.getLogger(__name__).info(
            "TIRX_PREFILL_MOE_STOCK_TAIL rank=%d layer=%d step_rows=%d rows=%d",
            ep_rank, moe.layer_id, step_rows, rows,
        )


def _aligned_contiguous(t):
    t = t.contiguous()
    return t.clone() if t.data_ptr() % 64 else t


def _packed_pair(pair, local_experts, n, k):
    import torch

    weight, scale = pair
    if weight.dtype != torch.uint8 or tuple(weight.shape) != (local_experts, n, k // 2):
        raise ValueError(f"unsupported TIRx packed weight: {weight.shape}, {weight.dtype}")
    if not weight.is_contiguous() or weight.data_ptr() % 64:
        raise ValueError("TIRx packed weight must be contiguous and 64-byte aligned")
    if (scale.dtype != torch.uint16 or tuple(scale.shape) != (local_experts, n, k // 64)
            or not scale.transpose(1, 2).is_contiguous() or scale.data_ptr() % 64):
        raise ValueError(f"unsupported TIRx scale geometry: {scale.shape}")
    if scale.numel() * scale.element_size() != local_experts * n * k // 32:
        raise ValueError(f"unsupported TIRx scale layout: {scale.shape}, {scale.dtype}")


def check_weights(experts, ep):
    _packed_pair(experts.mega_l1_weights, 416 // ep, 4608, 5120)
    _packed_pair(experts.mega_l2_weights, 416 // ep, 5120, 2304)


def _load_provider():
    for package in ("sglang.srt.layers.moe._tirx", "tirx_flash_mla"):
        path = f"{package}.kernels.mega_moe_fp4_ep_890p"
        try:
            return import_module(path)
        except ModuleNotFoundError as exc:
            if not (exc.name == path or path.startswith(f"{exc.name}.")):
                raise
    raise ImportError(
        "SGLANG_EXPERIMENT_PPU_TIRX_PREFILL_W4A4 requires a TIRx W4A4 "
        "provider compatible with M890P EP4/EP8 Prefill"
    )


class PrefillWorkspace:
    def __init__(self, group):
        provider = _load_provider()
        self._run = provider.fp4_fp4_mega_moe_ep_890p
        self.ws = provider.MegaMoE890PEPWorkspace.create(
            group, CHUNK_ROWS, 416, 6, 5120, 2304, enable_expert_balance=False,
        )
        self.ep = group.size()
        self.reported = set()
        self.buffer = self.ws.sym_buf

    def forward(self, x, ids, weights, experts, stats, clamp):
        import torch

        n = x.shape[0]
        if not (0 < n <= MAX_STEP_ROWS and x.dtype == torch.bfloat16 and x.shape[1] == 5120):
            raise ValueError(f"invalid TIRx EXTEND input {x.shape}, {x.dtype}")
        if ids.shape != weights.shape or ids.shape != (n, 6) or ids.dtype != torch.int64 or weights.dtype != torch.float32:
            raise ValueError("TIRx routing requires aligned [rows, 6] int64 IDs and FP32 weights")
        l1 = experts.mega_l1_weights
        l2 = experts.mega_l2_weights
        x, ids, weights = map(_aligned_contiguous, (x, ids, weights))
        y = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        private_stats = stats is not None and (stats.data_ptr() % 64 or not stats.is_contiguous())
        recv_stats = torch.zeros(stats.shape, device=stats.device, dtype=stats.dtype) if private_stats else stats
        for i in range(0, n, CHUNK_ROWS):
            rows = slice(i, min(i + CHUNK_ROWS, n))
            # All ranks have the same original EXTEND row count. Their chunk
            # boundaries and the provider's shape-selected schedules agree.
            self._run(
                x[rows], ids[rows], weights[rows], l1, l2, y[rows], self.ws,
                cumulative_local_expert_recv_stats=recv_stats, activation_clamp=clamp,
            )
        if private_stats:
            stats.add_(recv_stats)
        if n not in self.reported:
            self.reported.add(n)
            logging.getLogger(__name__).info(
                "TIRX_PREFILL_MOE_ENQUEUED rank=%d ep=%d physical=416 local=%d rows=%d chunks=%d chunk_cap=%d",
                self.ws.rank, self.ep, 416 // self.ep, n, (n + CHUNK_ROWS - 1) // CHUNK_ROWS, CHUNK_ROWS,
            )
        return y


workspace = lru_cache(maxsize=None)(PrefillWorkspace)
