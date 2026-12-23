"""UltraEP placement and replica weights for the PPU MegaMoE prefill path.

Master weights stay peer-visible for the lifetime of each layer. One local
replica pool per expert geometry is refilled before each layer, including graph
replays. MegaMoE retains token dispatch, GEMMs and combine.
"""

from __future__ import annotations

import inspect
import logging
import math
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from importlib import metadata
from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

_KERNELS = {"mxf4xmxf4": "fp4_fp4_mega_moe", "bf16xmxfp4": "bf16_fp4_mega_moe"}
# Six V4.1 Flash EP4 layers need 10327.5 MiB, leaving 0.5 MiB unused
# at the PPU's 8 MiB allocation granularity.
_LAYERS_PER_ALLOCATION = 6


@lru_cache(maxsize=2)
def require_runtime(mma_type: str):
    # Keep the wheel optional when the feature is disabled, including CPU CI.
    try:
        installed_version = metadata.version("ultra-ep")
    except metadata.PackageNotFoundError as exc:
        raise ValueError(
            "SGLANG_OPT_ULTRA_EP_PPU=1 requires the PPU ultra_ep wheel. "
            "Install it with: python3 -m pip install /path/to/ultra_ep-*.whl"
        ) from exc
    try:
        import ultra_ep.ppu
    except ImportError as exc:
        raise ValueError(
            f"ultra_ep {installed_version} is installed but its PPU backend "
            "cannot be imported; install the PPU ultra_ep wheel"
        ) from exc
    try:
        import deep_gemm
    except ImportError as exc:
        raise ValueError("PPU UltraEP requires the PPU DeepGEMM build") from exc
    name = _KERNELS[mma_type]
    kernel = getattr(deep_gemm, name, None)
    params = inspect.signature(kernel).parameters if callable(kernel) else {}
    if not {"l1_weights_replicas", "l2_weights_replicas"} <= params.keys():
        raise ValueError(
            f"PPU UltraEP requires DeepGEMM.{name} with "
            "l1_weights_replicas/l2_weights_replicas; upgrade PPU DeepGEMM"
        )
    if mma_type == "mxf4xmxf4":
        workspace = getattr(deep_gemm, "SymmBuffer", None)
        params = inspect.signature(workspace).parameters if callable(workspace) else {}
        if "base" not in params:
            raise ValueError(
                "PPU UltraEP W4A4 requires DeepGEMM.SymmBuffer(base=...) "
                "for shared native/UltraEP workspace views"
            )
    logger.info("UltraEP PPU wheel detected: ultra_ep %s", installed_version)
    return ultra_ep


def supports_ultra_ep() -> bool:
    # The PPU wheel builds its peer weight-pull kernel for ppu0015 only.
    platform = get_platform()
    return platform.is_sail and platform.device_sm == 89


def enabled_for_model() -> bool:
    from sglang.srt.runtime_context import (
        get_exec,
        remote_instance_transfer_engine_enabled,
    )

    if not envs.SGLANG_OPT_ULTRA_EP_PPU.get() or not supports_ultra_ep():
        return False

    # Keep externally published weight addresses stable. TIRx and SGLang EPLB
    # also own their expert layout and cannot consume UltraEP replica banks.
    if (
        is_decode_server()
        or envs.SGLANG_EXPERIMENT_PPU_TIRX_W4A4.get()
        or remote_instance_transfer_engine_enabled()
    ):
        return False
    cfg = get_exec().moe
    if (
        cfg.enable_eplb
        or cfg.ep_dispatch_algorithm is not None
        or cfg.ep_num_redundant_experts
        or cfg.init_expert_location != "trivial"
    ):
        if envs.SGLANG_OPT_ULTRA_EP_PPU.is_set():
            raise ValueError(
                "UltraEP cannot be combined with SGLang expert placement. "
                "Set SGLANG_OPT_ULTRA_EP_PPU=0 to keep SGLang placement."
            )
        return False
    if envs.SGLANG_OPT_ULTRA_EP_PPU_REDUNDANT_PER_RANK.get() <= 0:
        raise ValueError("SGLANG_OPT_ULTRA_EP_PPU_REDUNDANT_PER_RANK must be positive")
    if envs.SGLANG_OPT_ULTRA_EP_PPU_MIN_TOKENS_PER_RANK.get() < 0:
        raise ValueError(
            "SGLANG_OPT_ULTRA_EP_PPU_MIN_TOKENS_PER_RANK must be nonnegative"
        )
    return True


def is_decode_server() -> bool:
    from sglang.srt.runtime_context import get_disagg

    return get_disagg().disaggregation_mode == "decode"


def use_for_batch(forward_batch: ForwardBatch | None) -> bool:
    from sglang.srt.layers.dp_attention import get_is_extend_in_batch
    from sglang.srt.runtime_context import get_parallel

    if not envs.SGLANG_OPT_ULTRA_EP_PPU.get() or is_decode_server():
        return False
    # DP can mix decode/idle and extend ranks. All must join the same collective.
    # With one DP rank, TARGET_VERIFY can also set the shared extend flag.
    mode = forward_batch.forward_mode if forward_batch is not None else None
    if mode is None or not mode.is_extend_without_speculative():
        if not get_is_extend_in_batch():
            return False
        if mode is not None and not mode.is_idle() and get_parallel().attn_dp_size == 1:
            return False

    cp = forward_batch.attn_cp_metadata if forward_batch is not None else None
    minimum = envs.SGLANG_OPT_ULTRA_EP_PPU_MIN_TOKENS_PER_RANK.get()
    if cp is None or minimum <= 0:
        return True

    # Every EP peer, including idle ranks, must make the same decision.
    # Bounded replay updates these shared counts for the compact SWA tail.
    parallel = get_parallel()
    cp_size = parallel.attn_cp_size
    if (
        parallel.attn_dp_size != 1
        or cp_size != parallel.moe_ep_group.world_size
        or cp_size != parallel.tp_group.world_size
    ):
        return True
    counts = getattr(cp, "per_rank_actual_token", None)
    if counts is None or len(counts) != cp_size:
        return True
    return max(counts, default=0) >= minimum


class _WeightPool(msgspec.Struct):
    group: object
    end_layer: int
    allocation: object = None
    offset: int = 0

    def reserve(self, *, layer_id: int, mma_type: str, sizes: list[int]):
        nbytes = sum(sizes)
        if (
            self.allocation is None
            or self.offset + nbytes > self.allocation.tensor.numel()
        ):
            runtime = require_runtime(mma_type)
            count = min(_LAYERS_PER_ALLOCATION, self.end_layer - layer_id)
            self.allocation = runtime.ppu.symmetric.allocate_symmetric_tensor(
                self.group, nbytes * count, torch.uint8, device=torch.device("cuda")
            )
            self.offset = 0
        raw = self.allocation.tensor.narrow(0, self.offset, nbytes)
        self.offset += nbytes
        return self.allocation, raw.split(sizes)


_weight_pool: ContextVar[_WeightPool | None] = ContextVar(
    "ultra_ep_weight_pool", default=None
)


@contextmanager
def model_weight_pool(num_layers: int):
    """Scope the in-progress symmetric allocation to this V4 layer stack."""
    from sglang.srt.distributed import get_pp_indices
    from sglang.srt.layers.offloader import NoopOffloader, get_offloader
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    pool = None
    if (
        enabled_for_model()
        and parallel.moe_ep_size > 1
        and isinstance(get_offloader(), NoopOffloader)
        and torch.empty(0).is_cuda
    ):
        _, end = get_pp_indices(num_layers, parallel.pp_rank, parallel.pp_size)
        pool = _WeightPool(group=parallel.moe_ep_group.device_group, end_layer=end)
    token = _weight_pool.set(pool)
    try:
        yield
    finally:
        _weight_pool.reset(token)


def checkpoint_views(layer, *shapes):
    """Allocate MXFP4 checkpoint tensors (packed weights and scales are uint8)."""
    pool = _weight_pool.get()
    if pool is None or layer._mega_moe_mma_type not in _KERNELS:
        return (None,) * len(shapes)
    allocation, slices = pool.reserve(
        layer_id=layer.layer_id,
        mma_type=layer._mega_moe_mma_type,
        sizes=[math.prod(shape) for shape in shapes],
    )
    layer._ultra_ep_allocation = allocation
    layer._ultra_ep_slices = slices
    return tuple(raw.view(shape) for raw, shape in zip(slices, shapes))


def store_packed_weights(layer, l1, l2):
    """Reuse each checkpoint slice, including the packed N-major scale strides."""

    def store(raw, packed):
        # as_strided checks the whole allocation, not this layer's slice.
        span = 1 + sum((n - 1) * s for n, s in zip(packed.shape, packed.stride()))
        if (
            raw.nbytes != packed.nbytes
            or span != packed.numel()
            or packed.stride(0) != packed[0].numel()
        ):
            raise ValueError("UltraEP requires densely packed expert weights")
        view = raw.view(packed.dtype).as_strided(packed.shape, packed.stride())
        view.copy_(packed)
        return view

    # A loader may replace a Parameter's storage. Always pack into the original
    # symmetric slices so peer addresses refer to the registered allocation.
    w1, s1, w2, s2 = layer._ultra_ep_slices
    l1 = store(w1, l1[0]), store(s1, l1[1])
    l2 = store(w2, l2[0]), store(s2, l2[1])
    del layer._ultra_ep_slices
    return l1, l2


def _move_to_symmetric_memory(ultra_ep, group, experts, templates):
    """Fallback for draft models and loaders without symmetric checkpoint views."""
    allocation = ultra_ep.ppu.allocate_symmetric_expert_tensors(group, templates, 0)
    w1, s1, w2, s2 = allocation.tensors
    experts.w13_weight.data = w1
    experts.w13_weight_scale.data = s1
    experts.w2_weight.data = w2
    experts.w2_weight_scale.data = s2
    experts.mega_l1_weights = (w1, s1)
    experts.mega_l2_weights = (w2, s2)
    return allocation


def register_weights(experts, managers: dict) -> None:
    """Register prepared MXFP4 pairs before warmup, workspace sizing and capture."""
    if (
        not experts._mega_moe_weights_built
        or getattr(experts, "_mega_moe_mma_type", None) not in _KERNELS
        or getattr(experts, "_ultra_ep_manager", None) is not None
    ):
        return

    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().moe_ep_group.device_group
    if group.size() == 1:
        return
    ultra_ep = require_runtime(experts._mega_moe_mma_type)
    templates = (*experts.mega_l1_weights, *experts.mega_l2_weights)
    masters = int(templates[0].shape[0])
    replicas = envs.SGLANG_OPT_ULTRA_EP_PPU_REDUNDANT_PER_RANK.get()
    if masters * group.size() != experts.num_experts:
        raise ValueError(
            "UltraEP needs contiguous, evenly sharded logical master experts"
        )
    # Managers are scoped to a single model load. Only identical expert
    # layouts can share the rolling replica pool.
    key = (
        id(group),
        masters,
        replicas,
        experts._mega_moe_mma_type,
        tuple((t.shape[1:], t.stride()[1:], t.dtype, t.device) for t in templates),
    )
    manager = managers.get(key)
    allocation = getattr(experts, "_ultra_ep_allocation", None)
    if manager is None:
        if allocation is not None:
            # A small persistent replica bank can pin a large idle loader
            # segment. Release fully free segments once before creating it.
            torch.cuda.empty_cache()
        manager = ultra_ep.ppu.Manager(group, masters, replicas)
        managers[key] = manager

    if allocation is None:
        allocation = _move_to_symmetric_memory(ultra_ep, group, experts, templates)
        # Release the previous bank before allocating the next layer.
        del templates
        torch.cuda.empty_cache()

    w1, s1 = experts.mega_l1_weights
    w2, s2 = experts.mega_l2_weights
    manager.register_physical_weight_pool(
        experts.layer_id,
        ultra_ep.ppu.PhysicalWeightPool(
            w1=w1,
            w1_scale=s1,
            w1_peer_base_ptrs=allocation.peer_base_ptrs,
            w2=w2,
            w2_scale=s2,
            w2_peer_base_ptrs=allocation.peer_base_ptrs,
            keepalive=(allocation,),
        ),
    )
    if manager.replica_weight_pool() is None:
        replica_alloc = ultra_ep.ppu.allocate_local_expert_tensors(
            (w1, s1, w2, s2), replicas
        )
        manager.register_replica_weight_pool(
            ultra_ep.ppu.ReplicaWeightPool(
                *replica_alloc.tensors, keepalive=(replica_alloc,)
            )
        )
        logger.info(
            "UltraEP PPU prefill enabled: EP=%d, masters/rank=%d, replicas/rank=%d",
            group.size(),
            masters,
            replicas,
        )
    experts._ultra_ep_manager = manager


class Preparation(msgspec.Struct, frozen=True):
    topk_ids: torch.Tensor
    weight_event: object
    kernel_kwargs: dict


def prepare(experts, logical_ids: torch.Tensor) -> Preparation:
    from sglang.srt.runtime_context import get_buffer

    manager = getattr(experts, "_ultra_ep_manager", None)
    if manager is None:
        raise RuntimeError(
            "UltraEP weights were not registered before the first forward"
        )
    layer_id = int(experts.layer_id)
    # reroute mutates its input. Keep recorder/capturer references to logical
    # routes intact, and satisfy the PPU kernel's contiguous int64 contract.
    logical_ids = logical_ids.to(
        dtype=torch.int64, copy=True, memory_format=torch.contiguous_format
    )
    # No local-row threshold: an empty rank still joins the metadata collective
    # and may execute experts on behalf of the other CP/EP ranks.
    manager.update_placement(layer_id, logical_ids)
    event = manager.weight_sync(layer_id, async_finish=True)
    physical_ids = manager.reroute(layer_id, logical_ids)
    replica = manager.replica_weight_pool()
    if replica is None or event is None:
        raise RuntimeError("UltraEP replica pool or weight completion event is missing")
    state = get_buffer("ultra_ep.hit_marker", lambda: {"logged": False})
    if not state["logged"]:
        logger.info(
            "ULTRA_EP_PPU_HIT: prefill routing uses %d physical experts",
            manager.num_global_physical_experts,
        )
        state["logged"] = True
    return Preparation(
        topk_ids=physical_ids,
        weight_event=event,
        kernel_kwargs={
            "l1_weights_replicas": (replica.w1, replica.w1_scale),
            "l2_weights_replicas": (replica.w2, replica.w2_scale),
        },
    )
