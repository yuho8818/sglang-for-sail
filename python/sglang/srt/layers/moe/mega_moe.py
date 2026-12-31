# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Mega-MoE forward path and expert-weight prep shared by Deepseek V2/V4."""

from __future__ import annotations

import functools
import inspect
import logging
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.ops.layernorm.mhc_mega import mega_mhc_supports_shared_expert
from sglang.kernels.ops.moe.dsv4 import mega_moe_pre_dispatch
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.hardware_backend.sail.moe import ultra_ep
from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
from sglang.srt.layers.dp_attention import (
    get_dp_global_num_tokens,
    get_is_extend_in_batch,
)
from sglang.srt.layers.moe.mega_gate import run_mega_gate, should_use_mega_gate
from sglang.srt.layers.moe.mega_moe_sm80 import (
    SM80_INT8_MMA_TYPE,
    run_sm80_mega_routed,
)
from sglang.srt.layers.moe.mega_moe_sm90 import (
    is_sm90_fp8_mega_moe_available,
    run_sm90_mega_routed,
)
from sglang.srt.layers.moe.mega_moe_tirx import TirxRoutedWorkspace
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.models.deepseek_common.utils import _device_sm
from sglang.srt.multimodal.dsv41.vl_routing import vision_topk
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import is_hip, is_sail, is_sm100_supported
from sglang.srt.utils.common import ceil_div, get_bool_env_var

if TYPE_CHECKING:
    from deep_gemm import SymmBuffer

    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE


logger = logging.getLogger(__name__)

_MEGA_MOE_SYMM_BUFFER: dict = {}
_is_hip = is_hip()
_is_sail = is_sail()


class DeferredSharedOutput(NamedTuple):
    """Routed rows plus a replicated shared add deferred to the MegaMHC seam.

    A lightweight carrier private to the MegaMoE deferral path; it deliberately
    does not subclass MoEOutput/MergedMoEOutput so the transport's completion
    path never mistakes a real MoE output for a deferred shared add."""

    routed: torch.Tensor
    shared: torch.Tensor


def _use_amd_flydsl_mega_moe() -> bool:
    # DeepGEMM MegaMoE has no ROCm kernels: megamoe on ROCm is aiter MegaMoEv2.
    return _is_hip and get_moe_a2a_backend().is_megamoe()


def _ppu_mega_moe_mma_type(mma_type: str) -> str:
    """Translate per-layer precision labels to the PPU DeepGEMM API."""
    return {
        "fp8xfp8_channelwise": "fp8xfp8",
        "mxf4xmxf4": "fp4xfp4",
        "fp8xmxfp4": "fp8xfp4",
        "bf16xmxfp4": "bf16xfp4",
    }.get(mma_type, mma_type)


def _mega_moe_mma_type(experts) -> str:
    if experts._mega_moe_nvfp4:
        return "nvfp4xnvfp4"
    if _is_sail and experts is not None:
        mma_type = getattr(experts, "_mega_moe_mma_type", None)
        if mma_type is not None:
            return mma_type
    # Per layer: a draft may differ from the target (draft_model_build_scope).
    if experts._mega_moe_w4a4:
        return "mxf4xmxf4"
    # The kernel dispatches on the weight dtype: E4M3 weights are the W8A8
    # (fp8xfp8) kind, packed E2M1 weights (int8/uint8) are W4A8.
    return "fp8xfp8" if experts.w13_weight.dtype == torch.float8_e4m3fn else "fp8xfp4"


mega_moe_mma_type = _mega_moe_mma_type


@functools.lru_cache(maxsize=1)
def _mega_moe_max_num_sms() -> Optional[int]:
    if _is_sail and _device_sm == 80:
        return None
    if not _is_sail and _device_sm < 100:
        # The SM90 MegaMoE implementation does not use the whole-grid clustered
        # launch that needs a residency margin.
        return None

    # Physical count, not deep_gemm.get_num_sms(): two-batch overlap and the DSA
    # indexer reconfigure that process-wide, so reserving on top would compound.
    num_sms = torch.cuda.get_device_properties(device="cuda").multi_processor_count
    reserved_num_sms = max(envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS.get(), 0)
    return max(2, num_sms - reserved_num_sms)


@contextmanager
def _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
    max_num_sms = _mega_moe_max_num_sms()
    if max_num_sms is None:
        yield
        return

    current_num_sms = deep_gemm.get_num_sms()
    # Stay under an outer context's budget instead of claiming SMs back from it.
    target_num_sms = min(max_num_sms, current_num_sms)
    # Round down: the clustered launch needs an even CTA count.
    if not (_is_sail and _device_sm == 89):
        target_num_sms -= target_num_sms % 2
    if target_num_sms == current_num_sms:
        yield
        return

    deep_gemm.set_num_sms(target_num_sms)
    try:
        yield
    finally:
        deep_gemm.set_num_sms(current_num_sms)


def check_mega_moe_shapes(hidden: int, intermediate: int, mma_type: str) -> None:
    # SGLang's pre-dispatch requires 16-byte input SF rows (hidden % 512).
    # The pinned DeepGEMM FP8/FP4 path copies intermediate scales separately
    # from token TMA loads, so intermediate % 128 suffices, including V4.1
    # Flash's 2304-wide intermediate dimension. The MXFP4 path writes and loads
    # the intermediate SFs MN-major (token-contiguous) as well, so it needs the
    # same 128 only.
    # Keep the existing restrictions on the other MMA paths.
    scale_group = 16 if mma_type == "nvfp4xnvfp4" else 32
    align = 128 if mma_type in ("fp8xfp4", "fp8xfp8", "mxf4xmxf4") else 16 * scale_group
    hidden_align = 16 * scale_group
    if mma_type == "fp8xfp8_channelwise":
        # PPU channelwise FP8 uses one FP32 scale per token.
        hidden_align, align = 256, 128
    if hidden % hidden_align != 0 or intermediate % align != 0:
        raise ValueError(
            f"DeepGEMM MegaMoE ({mma_type}) needs hidden_size to be a multiple "
            f"of {hidden_align} and moe_intermediate_size to be a multiple of "
            f"{align}; got "
            f"hidden_size={hidden}, moe_intermediate_size={intermediate}. "
            "Use another --moe-a2a-backend for this model."
        )


def _get_mega_moe_symm_buffer(
    group,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_shared_experts: int = 0,
    *,
    mma_type: str,
    activation: str = "swiglu",
    ultra_ep_manager=None,
    use_ultra_ep: bool = False,
) -> SymmBuffer:
    import deep_gemm

    channelwise = _is_sail and mma_type == "fp8xfp8_channelwise"
    if (
        _is_sail
        and _device_sm == 89
        and envs.SGLANG_EXPERIMENT_PPU_TIRX_W4A4.get()
        and TirxRoutedWorkspace.supports(
            group.size(),
            num_experts,
            num_topk,
            hidden,
            intermediate_hidden,
            num_max_tokens_per_rank,
            num_shared_experts,
            mma_type,
            activation,
        )
    ):
        key = (TirxRoutedWorkspace, group, num_max_tokens_per_rank)
        if key not in _MEGA_MOE_SYMM_BUFFER:
            _MEGA_MOE_SYMM_BUFFER[key] = TirxRoutedWorkspace(
                group, num_max_tokens_per_rank
            )
        return _MEGA_MOE_SYMM_BUFFER[key]
    if _is_sail:
        mma_type = _ppu_mega_moe_mma_type(mma_type)

    logical_experts = num_experts
    share_workspace = ultra_ep_manager is not None and mma_type == "fp4xfp4"
    if ultra_ep_manager is not None and (use_ultra_ep or share_workspace):
        num_experts = ultra_ep_manager.num_global_physical_experts

    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        key = (
            id(group),
            num_max_tokens_per_rank,
            num_experts,
            num_topk,
            hidden,
            intermediate_hidden,
            mma_type,
            channelwise,
            activation,
            num_shared_experts,
            deep_gemm.get_num_sms(),
        )
        buf = _MEGA_MOE_SYMM_BUFFER.get(key)
        if buf is None:
            # DeepGEMM shares the MMA name, but the scale layouts need distinct buffers.
            buffer_kwargs = {"quantization": "channelwise"} if channelwise else {}
            buf = deep_gemm.get_symm_buffer_for_mega_moe(
                group,
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
                num_shared_experts=num_shared_experts,
                mma_type=mma_type,
                activation=activation,
                **buffer_kwargs,
            )
            _MEGA_MOE_SYMM_BUFFER[key] = buf
            # Only the SM100 kernels read the SM locality map.
            # Cache it and stop the MLOPart MPS helper, which blocks cuda-checkpoint.
            if is_sm100_supported():
                _destroy_mega_moe_localizer()
        if share_workspace:
            # Build both layouts before execution/capture. The physical buffer
            # owns staging and protocol state even for native decode batches.
            view_key = key + (logical_experts,)
            view = _MEGA_MOE_SYMM_BUFFER.get(view_key)
            if view is None:
                view = deep_gemm.SymmBuffer(
                    group,
                    logical_experts,
                    num_max_tokens_per_rank,
                    num_topk,
                    hidden,
                    intermediate_hidden,
                    num_shared_experts=num_shared_experts,
                    mma_type=mma_type,
                    activation=activation,
                    base=buf,
                )
                _MEGA_MOE_SYMM_BUFFER[view_key] = view
            if not use_ultra_ep:
                return view
    return buf


def _destroy_mega_moe_localizer() -> None:
    """Stop DeepGEMM's MLOPart helper and wait for its MPS daemon and server to exit;
    `deep_gemm.destroy_localizer` returns before the server frees its device memory."""
    import deep_gemm
    import psutil

    mps = []
    try:
        from deep_gemm.utils import mlopart

        helper = mlopart._mlopart
        if helper is not None:
            mps = psutil.Process(helper.client.pid).children(recursive=True)
    except (ImportError, AttributeError, psutil.Error):
        pass
    deep_gemm.destroy_localizer()
    # On B300 a 5 s pause was enough for the MPS server to free its memory;
    # not tuned further.
    _, alive = psutil.wait_procs(mps, timeout=5)
    if alive:
        logger.warning(
            f"MLOPart MPS processes still running after 5 s: {[p.pid for p in alive]}"
        )


def is_mega_moe_experts_ready(experts) -> bool:
    if not experts._mega_moe_weights_built:
        return False
    if _is_sail:
        if getattr(experts, "_mega_moe_mma_type", None) == SM80_INT8_MMA_TYPE:
            return _device_sm == 80
        if getattr(experts, "_ultra_ep_manager", None) is not None:
            return True
        return _device_sm >= 89 and _mega_moe_mma_type(experts) in (
            "mxf4xmxf4",
            "fp8xfp8_channelwise",
        )
    if _device_sm == 90:
        return is_sm90_fp8_mega_moe_available(experts)
    # The SM100 mega kernels exist for compute capability 10.x only.
    return _device_sm // 10 == 10


_MEGA_HIT_LOGGER = logging.getLogger("mega_moe")


# One-shot feature marker: the first batch the MegaMoE gate admits is the startup
# warmup batch, so a single line proves the accelerated path is actually live.
def _mega_moe_hit_state():
    from sglang.srt.runtime_context import get_buffer

    return get_buffer("mega_moe.hit_marker", lambda: {"logged": False})


def _log_mega_moe_hit(moe) -> None:
    # Only the summary of what is already on the object is reported (no extra
    # lookups), and after the first hit the cost is a module-flag read.
    state = _mega_moe_hit_state()
    if state["logged"]:
        return
    state["logged"] = True
    experts = moe.experts
    _MEGA_HIT_LOGGER.warning(
        "MEGA_MOE_HIT MegaMoE path is live (one-shot marker, per rank): "
        "first_hit_layer=%s experts=%s mma=%s n_shared_experts=%s",
        getattr(moe, "prefix", "?"),
        getattr(experts, "num_experts", "?"),
        _mega_moe_mma_type(experts),
        getattr(moe, "n_shared_experts", "?"),
    )


def should_use_mega_moe(moe: DeepseekV2MoE, hidden_states: torch.Tensor) -> bool:
    if _use_amd_flydsl_mega_moe():
        from sglang.srt.layers.moe.mega_moe_flydsl import (
            should_use_mega_moe as should_use_flydsl_mega_moe,
        )

        return should_use_flydsl_mega_moe(moe, hidden_states)

    if not get_moe_a2a_backend().is_megamoe():
        return False
    if not is_mega_moe_experts_ready(moe.experts):
        return False
    if get_is_capture_mode():
        return True

    global_num_tokens = get_dp_global_num_tokens()
    if global_num_tokens and not is_dsa_enable_prefill_cp():
        max_tokens_per_rank = max(global_num_tokens)
        if len(global_num_tokens) > 1:
            parallel = get_parallel()
            if parallel.attn_dp_size > 1 and parallel.attn_cp_size == 1:
                max_tokens_per_rank = ceil_div(
                    max_tokens_per_rank, parallel.attn_tp_size
                )
    else:
        max_tokens_per_rank = hidden_states.shape[0]
    cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    if max_tokens_per_rank <= cap:
        _log_mega_moe_hit(moe)
        return True
    if getattr(moe.experts, "_mega_moe_mma_type", None) == SM80_INT8_MMA_TYPE:
        raise ValueError(
            f"INT8 MegaMoE needs {max_tokens_per_rank} tokens per rank, but "
            f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK is {cap}."
        )
    assert not getattr(moe.experts, "_mega_moe_weights_localized", False), (
        f"mega MoE: {max_tokens_per_rank} tokens per rank exceed "
        f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK={cap}; localized "
        f"weights have no non-mega fallback — raise the env var to cover the "
        f"per-rank rows"
    )
    return False


def should_fuse_mega_moe_shared_experts(moe: DeepseekV2MoE) -> bool:
    # DeepGEMM's in-kernel shared expert takes FP8 weights on SM100 fp8xfp4 only.
    return (
        get_moe_a2a_backend().is_megamoe()
        and getattr(moe.experts, "_mega_moe_weights_built", False)
        and is_sm100_supported()
        and _mega_moe_mma_type(moe.experts) == "fp8xfp4"
        and moe.shared_experts_is_fp8
        and moe.shared_experts_weight_block_size is not None
        and moe.shared_experts_weight_block_size[1] % 32 == 0
    )


@functools.lru_cache(maxsize=1)
def _supports_fp4_recv_stats() -> bool:
    import deep_gemm

    try:
        return (
            "cumulative_local_expert_recv_stats"
            in inspect.signature(deep_gemm.fp4_fp4_mega_moe).parameters
        )
    except (AttributeError, TypeError, ValueError):
        return False


@functools.cache
def _prefill_shared_stream(device):
    return torch.cuda.Stream(device=device)


def _shared_schedule(moe, forward_batch):
    if (
        not _is_sail
        or _device_sm != 89
        or forward_batch is None
        or not forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed()
        or getattr(moe.experts, "_ultra_ep_manager", None) is not None
        or getattr(moe.config, "model_type", None) != "deepseek_v41"
        or moe.config.hidden_size != 5120
        or not get_exec().features.enable_decoder_swa_bounded_replay
        or get_is_capture_mode()
        or is_dsa_enable_prefill_cp()
        or moe.num_fused_shared_experts
        or moe.mega_shared_l1_weights is not None
        or _mega_moe_mma_type(moe.experts) != "mxf4xmxf4"
    ):
        return None
    sources = getattr(moe.config, "kv_source_layer_ids", None)
    if not sources or not 0 <= moe.layer_id < moe.config.num_hidden_layers:
        return None
    # enter_late_layer_dp publishes the same real tail counts to every peer.
    # Do not choose a schedule using this rank's padded activation length.
    counts = forward_batch.global_num_tokens_cpu
    parallel = get_parallel()
    if not (
        counts is not None
        and len(counts) == parallel.attn_dp_size == 8
        and parallel.moe_ep_group.device_group.size() == 8
        and parallel.attn_cp_size == parallel.attn_tp_size == 1
        and not torch.cuda.is_current_stream_capturing()
    ):
        return None
    if moe.layer_id >= max(sources):
        return "tail" if all(0 < n <= 2048 for n in counts) else None
    # Consume the shared input on the current stream before routed dispatch can overwrite it.
    if (
        counts[0] in (8192, 32768)
        and getattr(forward_batch, "uniform_mxfp4_extend_rows", 0) == counts[0]
        and list(counts) == [counts[0]] * 8
        and moe.layer_id < 20
        and getattr(forward_batch, "tbo_split_seq_index", None) is None
        and envs.SGLANG_OPT_PPU_MXFP4_PREFILL_SHARED.get()
        and envs.SGLANG_OPT_PPU_MXFP4_PREFILL.get()
        and not envs.SGLANG_OPT_PPU_MXFP4_PREFILL_SKIP_BF16.get()
        and envs.SGLANG_OPT_DSV41_MEGA_MHC_ROUTED_MXFP4.get()
    ):
        return "serial_mxfp4"
    if all(0 < n <= 560 for n in counts):
        return "tail"
    if not all(0 < n <= 4096 for n in counts):
        return None
    import deep_gemm

    if (
        callable(getattr(deep_gemm, "set_mega_moe_phase_config", None))
        and deep_gemm.get_num_sms() == 39
        and torch.cuda.get_device_properties("cuda").multi_processor_count == 39
        and _mega_moe_max_num_sms() in (None, 39)
    ):
        if (
            getattr(forward_batch, "is_uniform_4k_extend", False) is True
            and all(n == 4096 for n in counts)
            and getattr(forward_batch, "tbo_split_seq_index", None) is None
            and moe.layer_id < 20
            and envs.SGLANG_OPT_PPU_MXFP4_PREFILL_SHARED.get()
            and envs.SGLANG_OPT_PPU_MXFP4_PREFILL.get()
            and not envs.SGLANG_OPT_PPU_MXFP4_PREFILL_SKIP_BF16.get()
        ):
            return "reduce"
        return "front"
    return None


def _run_staged_prefill(phase, launch, shared, hidden_states):
    main = torch.cuda.current_stream(hidden_states.device)
    side = _prefill_shared_stream(hidden_states.device)
    try:
        phase(7, 0)
        launch()
        reduce_only = getattr(shared, "reduce_only", False)
        if reduce_only:
            # Reserve the full device for routed L2. Run the replicated
            # shared MLP in parallel with just the reduction (phase 4).
            phase(8, 39)
            launch()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            hidden_states.record_stream(side)
            shared()
        if not reduce_only:
            phase(8, 29)
            launch()
        phase(4, 0)
        launch()
    finally:
        phase(0, 0)
        main.wait_stream(side)


def forward_mega_moe(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: Optional[ForwardBatch] = None,
    input_ids_global: Optional[torch.Tensor] = None,
    leave_output_sum: bool = False,
) -> torch.Tensor | DeferredSharedOutput:
    if _use_amd_flydsl_mega_moe():
        from sglang.srt.layers.moe.mega_moe_flydsl import (
            forward_mega_moe as forward_flydsl_mega_moe,
        )

        return forward_flydsl_mega_moe(
            moe, hidden_states, forward_batch, input_ids_global
        )

    num_tokens = hidden_states.shape[0]
    fused_shared = moe.mega_shared_l1_weights is not None
    fork_mega_moe = (
        moe.alt_stream is not None
        and (fused_shared or moe.num_fused_shared_experts == 0)
        and num_tokens > 0
        and get_is_capture_mode()
        and mega_moe_mma_type(moe.experts) != SM80_INT8_MMA_TYPE
    )

    shared_input = None
    if (
        fork_mega_moe
        and not fused_shared
        and forward_batch is not None
        and forward_batch.forward_mode.is_target_verify()
    ):
        shared_input = _shared_mhc_mxfp4_input(moe, hidden_states)

    if fork_mega_moe:
        current_stream = torch.cuda.current_stream()
        moe.alt_stream.wait_stream(current_stream)
        mega_stream_ctx = torch.cuda.stream(moe.alt_stream)
    else:
        mega_stream_ctx = nullcontext()

    down_sms = envs.SGLANG_OPT_MEGA_MOE_SHARED_DOWN_SMS.get()
    use_ultra_ep = (
        _is_sail
        and getattr(moe.experts, "_ultra_ep_manager", None) is not None
        and ultra_ep.use_for_batch(forward_batch)
    )
    prepared_gate = None
    if (
        _is_sail
        and get_bool_env_var("SGLANG_OPT_PPU_SHARED_MXFP4_INPUT_REUSE")
        and fork_mega_moe
        and not fused_shared
        and not use_ultra_ep
        and num_tokens == 256
        and forward_batch is not None
        and forward_batch.forward_mode.is_target_verify()
        and _mega_moe_mma_type(moe.experts) == "mxf4xmxf4"
        and getattr(hidden_states, MEGA_MOE_INPUT_TAG, None) is not None
        and should_use_mega_gate(moe, hidden_states, forward_batch)
    ):
        buf = _mega_moe_buffer(moe, use_ultra_ep=False)
        if _mega_moe_input_in_buffer(hidden_states, buf, num_tokens):
            direct_input = _shared_mhc_mxfp4_input(
                moe, hidden_states, direct_buffer=buf
            )
            if direct_input is not None:
                with mega_stream_ctx:
                    routing = _stage_mega_gate(
                        moe, hidden_states, forward_batch, input_ids_global, buf, False,
                        shared_overlap=fork_mega_moe and not fused_shared,
                    )
                prepared_gate = (buf, routing)
                # Only in-buffer routing skips pre-dispatch and leaves the
                # shared operand available to both streams.
                if routing is not None and routing.in_buffer:
                    shared_input = direct_input
                    if not getattr(moe, "_reported_shared_mxfp4_input_reuse", False):
                        moe._reported_shared_mxfp4_input_reuse = True
                        logger.info("Shared Gate/Up reuses MegaMHC FP4 input")

    shared_stream = None
    schedule = None if fork_mega_moe else _shared_schedule(moe, forward_batch)
    staged_shared = None
    if schedule in ("front", "reduce"):
        shared_output = None

        operand = None
        # Save a private snapshot before the routed dispatch can reuse the buffer.
        if schedule == "reduce" and num_tokens == 4096:
            operand = _shared_mhc_mxfp4_input(moe, hidden_states, prefill=True)
        elif (
            schedule == "front"
            and num_tokens == 2048
            and moe.layer_id < 20
            and getattr(forward_batch, "is_uniform_2k_extend", False) is True
            and getattr(forward_batch, "tbo_split_seq_index", None) is None
            and list(forward_batch.global_num_tokens_cpu) == [2048] * 8
            and envs.SGLANG_OPT_PPU_MXFP4_PREFILL_SHARED_INPUT_2K.get()
            and envs.SGLANG_OPT_PPU_MXFP4_PREFILL_SHARED.get()
            and envs.SGLANG_OPT_PPU_MXFP4_PREFILL.get()
            and not envs.SGLANG_OPT_PPU_MXFP4_PREFILL_SKIP_BF16.get()
            and envs.SGLANG_OPT_DSV41_MEGA_MHC_ROUTED_MXFP4.get()
        ):
            operand = _snapshot_shared_input_2k(moe, forward_batch, hidden_states)

        def staged_shared():
            nonlocal shared_output
            if operand is not None:
                stream = torch.cuda.current_stream(hidden_states.device)
                for tensor in operand:
                    tensor.record_stream(stream)
                if schedule == "reduce":
                    shared_output = _try_shared_mxfp4_prefill(
                        moe, forward_batch, hidden_states, operand
                    )
                    if shared_output is not None:
                        return
            shared_output = moe._forward_shared_experts(
                hidden_states,
                gate_up_sms=10 if schedule == "front" else None,
                pre_quant_input=operand,
            )
            if schedule == "front" and operand is not None:
                last = int(forward_batch.contains_last_prefill_chunk)
                marker = "_reported_front2k_final" if last else "_reported_front2k_mid"
                if not getattr(moe, marker, False):
                    logger.info(
                        "C2_REUSE rank=%d layer=%d rows=2048 last=%d",
                        get_parallel().moe_ep_group.device_group.rank(),
                        moe.layer_id,
                        last,
                    )
                    setattr(moe, marker, True)

        staged_shared.reduce_only = schedule == "reduce"

    elif schedule == "serial_mxfp4":
        shared_output = _try_serial_mxfp4_prefill(moe, forward_batch, hidden_states)
        if shared_output is None:
            shared_output = moe._forward_shared_experts(hidden_states)

    elif schedule == "tail":
        current_stream = torch.cuda.current_stream(hidden_states.device)
        shared_stream = _prefill_shared_stream(hidden_states.device)
        shared_stream.wait_stream(current_stream)
        with torch.cuda.stream(shared_stream):
            hidden_states.record_stream(shared_stream)
            shared_output = moe._forward_shared_experts(hidden_states)
    elif (
        _is_sail
        and 0 < down_sms < 39
        and fork_mega_moe
        and not fused_shared
        and moe.shared_experts_is_fp8
        and forward_batch is not None
        and forward_batch.forward_mode.is_target_verify()
        and hidden_states.shape == (256, 5120)
        and torch.cuda.get_device_properties(hidden_states.device).multi_processor_count == 39
    ):
        shared_output = moe._forward_shared_experts(hidden_states, down_sms=down_sms)
    else:
        shared_output = (
            None if fused_shared else moe._forward_shared_experts(
                hidden_states, pre_quant_input=shared_input
            )
        )

    # The recorder's row has logical width. With replicas, keep the sender
    # histogram from top-k instead of passing that row to the physical kernel.
    record = nullcontext() if use_ultra_ep else _record_mega_moe_recv_counts(moe)
    with mega_stream_ctx, record as eplb_load_row:
        y = _run_mega_routed(
            moe,
            hidden_states,
            forward_batch,
            input_ids_global,
            num_tokens,
            eplb_load_row=eplb_load_row,
            use_ultra_ep=use_ultra_ep,
            staged_shared=staged_shared,
            shared_overlap=fork_mega_moe and not fused_shared,
            prepared_gate=prepared_gate,
        )

    if schedule in ("front", "reduce"):
        if shared_output is None:
            # A different backend may have returned before the staged launch.
            shared_output = moe._forward_shared_experts(hidden_states)
        if shared_output is not None:
            shared_output.record_stream(torch.cuda.current_stream(hidden_states.device))
    if fork_mega_moe:
        current_stream.wait_stream(moe.alt_stream)
    if shared_stream is not None:
        current_stream.wait_stream(shared_stream)
        if shared_output is not None:
            shared_output.record_stream(current_stream)

    if shared_output is not None:
        if (
            leave_output_sum
            and _is_sail
            and envs.SGLANG_SAIL_OPT_DSV41_MEGA_MHC_SHARED_ADD.get()
            and mega_mhc_supports_shared_expert()
        ):
            # Defer the replicated shared add to the MegaMHC boundary seam.
            return DeferredSharedOutput(y, shared_output)
        y.add_(shared_output)
    return y


def _mega_moe_buffer(moe: DeepseekV2MoE, *, use_ultra_ep: bool = False):
    from sglang.srt.runtime_context import get_parallel

    return _get_mega_moe_symm_buffer(
        get_parallel().moe_ep_group.device_group,
        num_experts=moe.experts.num_experts,
        num_max_tokens_per_rank=(
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
        ),
        num_topk=moe.config.num_experts_per_tok + moe.num_fused_shared_experts,
        hidden=moe.config.hidden_size,
        intermediate_hidden=moe.config.moe_intermediate_size,
        num_shared_experts=(
            0 if moe.mega_shared_l1_weights is None else moe.n_shared_experts
        ),
        mma_type=_mega_moe_mma_type(moe.experts),
        ultra_ep_manager=getattr(moe.experts, "_ultra_ep_manager", None),
        use_ultra_ep=use_ultra_ep,
    )


def allocate_mega_moe_buffers(model: torch.nn.Module) -> None:
    """Allocate the MegaMoE symmetric buffers before the KV cache is sized, so the
    KV budget charges them like the weights rather than the runtime slack."""
    if not get_moe_a2a_backend().is_megamoe() or _use_amd_flydsl_mega_moe():
        return
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    # Target and draft may reuse the same layer IDs and shapes. Keep managers
    # local to this model, with their lifetime tied to its expert modules.
    managers = {} if ultra_ep.enabled_for_model() else None

    buffers = {}
    for module in model.modules():
        if not isinstance(module, DeepseekV2MoE):
            continue
        if managers is not None:
            ultra_ep.register_weights(module.experts, managers)
        if is_mega_moe_experts_ready(module.experts):
            buf = _mega_moe_buffer(module)
            buffers[id(buf)] = buf
            if (
                getattr(module.experts, "_ultra_ep_manager", None) is not None
                and _mega_moe_mma_type(module.experts) == "bf16xmxfp4"
            ):
                # W4A16 cannot alias layouts with different expert counts.
                buf = _mega_moe_buffer(module, use_ultra_ep=True)
                buffers[id(buf)] = buf
    if buffers:
        logger.info(
            "MegaMoE symmetric buffers resident before KV cache sizing: "
            f"{len(buffers)}, "
            f"{sum(b.buffer.nbytes for b in buffers.values()) / (1 << 30):.2f} GB"
        )
    if _is_mega_moe_localization_enabled():
        # Localization (re)started the MLOPart helper. The stop on buffer creation
        # misses a reused buffer (MTP draft) and one created at the first forward.
        _destroy_mega_moe_localizer()


MEGA_MOE_INPUT_TAG = "_mega_moe_input_in_buffer"
PPU_MHC_ROUTED_MXFP4_TAG = "_ppu_mhc_routed_mxfp4"
# Prefill reuses the MHC FP4 output as pre-dispatch input: one quantize pass
# instead of a second full-token quantization in pre-dispatch.
MAX_PPU_MHC_ROUTED_MXFP4_ROWS = 32768


class MegaMoeInput(NamedTuple):
    buf: SymmBuffer
    num_tokens: int
    x: torch.Tensor
    routed_sf: torch.Tensor
    shared_sf: torch.Tensor
    shared_block_m: int

    def views(self):
        return (self.x, self.routed_sf, self.shared_sf, self.shared_block_m)

    def mark(self, rows: torch.Tensor) -> None:
        setattr(rows, MEGA_MOE_INPUT_TAG, (self.buf, self.num_tokens))


class MegaMoeFp4Input(NamedTuple):
    """SAIL W4A4: MegaMHC writes the routed activation straight into the buffer."""

    buf: SymmBuffer
    num_tokens: int
    y_fp4: torch.Tensor
    y_fp4_sf: torch.Tensor

    def mark(self, rows: torch.Tensor) -> None:
        setattr(rows, MEGA_MOE_INPUT_TAG, (self.buf, self.num_tokens))


def _mega_moe_input_in_buffer(rows: torch.Tensor, buf, num_tokens: int) -> bool:
    tag = getattr(rows, MEGA_MOE_INPUT_TAG, None)
    return tag is not None and tag[0] is buf and tag[1] == num_tokens


def _valid_mxfp4_matrix(tensor, dtype, rows, cols, device, *, transposed=False):
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.dtype == dtype
        and tensor.device == device
        and tuple(tensor.shape) == (rows, cols)
        and tensor.stride() == ((1, rows) if transposed else (cols, 1))
        and tensor.data_ptr() % 16 == 0
    )


def _try_shared_mxfp4_prefill(moe, batch, hidden, operand):
    # Called only by the existing staged reduce callback, after record_stream.
    # The only local choice is which implementation of the replicated MLP to run.
    if torch.is_grad_enabled() or not batch.forward_mode.is_extend_without_speculative():
        return None
    m = getattr(moe, "shared_experts", None)
    up, down = getattr(m, "gate_up_proj", None), getattr(m, "down_proj", None)
    dev = hidden.device
    check = _valid_mxfp4_matrix
    if not (
        type(m).__name__ == "DeepseekV2MLP"
        and type(up).__name__ == "MergedColumnParallelLinear"
        and type(down).__name__ == "RowParallelLinear"
        and type(m.act_fn).__name__ == "SiluAndMul"
        and m.swiglu_limit == 10.0
        and not m.use_fused_clamp_act_mul
        and up.tp_group is None
        and down.tp_group is None
        and up.parallel_group == down.parallel_group == "replicated"
        and not up.gather_output
        and not down.reduce_results
        and not down.use_dp_attention_reduce
        and not down.use_decode_attn_tp
        and down.input_is_parallel
        and up.bias is None
        and down.bias is None
        and type(up.quant_method).__name__
        == type(down.quant_method).__name__
        == "Mxfp4LinearMethod"
        and up.quant_method.supports_shared_mhc_mxfp4
        and not any(
            module._forward_hooks or module._forward_pre_hooks
            for module in (m, up, down, m.act_fn)
        )
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and hidden.is_cuda
        and hidden.dtype == torch.bfloat16
        and tuple(hidden.shape) == (4096, 5120)
        and type(operand).__name__ == "SharedMxfp4Input"
        and check(operand.codes, torch.uint8, 4096, 2560, dev)
        and check(operand.scales, torch.uint16, 4096, 80, dev, transposed=True)
        and check(up.weight, torch.uint8, 2560, 4608, dev, transposed=True)
        and check(up.weight_scale, torch.uint16, 4608, 80, dev, transposed=True)
        and check(down.weight, torch.uint8, 1152, 5120, dev, transposed=True)
        and check(down.weight_scale, torch.uint16, 5120, 36, dev, transposed=True)
    ):
        return None

    from sglang.kernels.ops.activation.silu_mul_quant import (
        silu_and_mul_post_quant_mxfp4_bf16_rne,
    )
    from sglang.srt.layers.quantization.mxfp4 import gemm_nt_f4f4bf16

    # Same BF16 GateUp GEMM as the stock SharedMxfp4Input dispatch.
    gate_up = torch.empty((4096, 4608), dtype=torch.bfloat16, device=dev)
    gemm_nt_f4f4bf16(
        operand.codes, operand.scales, up.weight.t(), up.weight_scale, None, gate_up
    )
    result = silu_and_mul_post_quant_mxfp4_bf16_rne(gate_up, m.swiglu_limit)
    if not (
        isinstance(result, tuple)
        and len(result) == 2
        and check(result[0], torch.uint8, 4096, 1152, dev)
        and check(result[1], torch.uint16, 4096, 36, dev, transposed=True)
    ):
        return None
    codes, scales = result
    out = torch.empty((4096, 5120), dtype=torch.bfloat16, device=dev)
    gemm_nt_f4f4bf16(codes, scales, down.weight.t(), down.weight_scale, None, out)
    if not getattr(moe, "_reported_shared_mxfp4_prefill", False):
        moe._reported_shared_mxfp4_prefill = True
        logger.info(
            "Shared MXFP4 Prefill with BF16 rounding: rank=%d layer=%d rows=4096",
            get_parallel().moe_ep_group.device_group.rank(),
            moe.layer_id,
        )
    return out


def _snapshot_shared_input_2k(moe, batch, hidden):
    from sglang.srt.model_executor.forward_mode import ForwardMode

    # Front uses a separate stream after the routed dispatch. Never pass it
    # views into the symmetric buffer which the dispatch may already overwrite.
    source = getattr(hidden, MEGA_MOE_INPUT_TAG, None)
    mlp = getattr(moe, "shared_experts", None)
    up = getattr(mlp, "gate_up_proj", None)
    method = getattr(up, "quant_method", None)
    dev = hidden.device
    check = _valid_mxfp4_matrix
    if not (
        batch.forward_mode == ForwardMode.EXTEND
        and not torch.is_grad_enabled()
        and hidden.is_cuda
        and check(hidden, torch.bfloat16, 2048, 5120, dev)
        and isinstance(source, tuple)
        and len(source) == 2
        and source[1] == 2048
        and getattr(hidden, PPU_MHC_ROUTED_MXFP4_TAG, None) is None
        and getattr(hidden, "_ppu_mhc_shared_token_fp8", None) is None
        and type(mlp).__name__ == "DeepseekV2MLP"
        and type(up).__name__ == "MergedColumnParallelLinear"
        and type(method).__name__ == "Mxfp4LinearMethod"
        and method.supports_shared_mhc_mxfp4
        and up.tp_group is None
        and up.parallel_group == "replicated"
        and not up.gather_output
        and up.bias is None
        and check(up.weight, torch.uint8, 2560, 4608, dev, transposed=True)
        and check(up.weight_scale, torch.uint16, 4608, 80, dev, transposed=True)
        and not any(
            m._forward_hooks or m._forward_pre_hooks for m in (mlp, up)
        )
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
    ):
        return None
    buf = source[0]
    if (
        getattr(buf, "num_max_tokens_per_rank", 0) < 2048
        or not isinstance(getattr(buf, "x", None), torch.Tensor)
        or not isinstance(getattr(buf, "x_sf", None), torch.Tensor)
        or buf.x.ndim != 2
        or buf.x_sf.ndim != 4
        or min(buf.x_sf.shape[:2]) == 0
    ):
        return None
    codes, scales = buf.x[:2048], buf.x_sf[0, 0, :2048]
    if check(scales, torch.uint8, 2048, 160, dev):
        scales = scales.view(torch.uint16)
    if not (
        check(codes, torch.uint8, 2048, 2560, dev)
        and check(scales, torch.uint16, 2048, 80, dev)
    ):
        return None
    from sglang.srt.layers.quantization.ppu_shared_guard import guarded_shared_mxfp4

    return guarded_shared_mxfp4(hidden, codes, scales)


def _shared_mhc_mxfp4_input(moe, hidden_states, direct_buffer=None, *, prefill=False):
    rows = hidden_states.shape[0]
    source = getattr(hidden_states, MEGA_MOE_INPUT_TAG, None)
    gate_up = getattr(getattr(moe, "shared_experts", None), "gate_up_proj", None)
    method = getattr(gate_up, "quant_method", None)
    if (
        (prefill and (rows != 4096 or direct_buffer is not None))
        or (not prefill and rows != (512 if direct_buffer is None else 256))
        or source is None
        or source[0] is None
        or source[1] != rows
        or (direct_buffer is not None and source[0] is not direct_buffer)
        or not getattr(method, "supports_shared_mhc_mxfp4", False)
        or tuple(hidden_states.shape) != (rows, 5120)
        or hidden_states.dtype != torch.bfloat16
    ):
        return None
    buffer = source[0]
    if buffer.x_sf.ndim != 4 or buffer.x.ndim != 2:
        return None
    codes = buffer.x[:rows]
    scales = buffer.x_sf[0, 0, :rows]
    if scales.dtype == torch.uint8 and tuple(scales.shape) == (rows, 160):
        scales = scales.view(torch.uint16)
    if (
        codes.dtype != torch.uint8
        or scales.dtype != torch.uint16
        or tuple(codes.shape) != (rows, 2560)
        or tuple(scales.shape) != (rows, 80)
        or not (codes.is_contiguous() and scales.is_contiguous())
    ):
        return None
    from sglang.srt.layers.quantization.ppu_shared_mxfp4_input import (
        copy_shared_mxfp4,
    )

    if direct_buffer is not None:
        # Dense GEMM still needs the scale columns in physical column-major order.
        return copy_shared_mxfp4(codes, scales, copy_codes=False)

    # The routed pre-dispatch can overwrite the symmetric buffer after fork.
    # Stage a private operand while the previous layer still owns these rows.
    if not prefill and not method._reported_shared_mhc_mxfp4:
        method._reported_shared_mhc_mxfp4 = True
        print(f"Shared gate-up reuses MHC FP4 at {rows} rows", flush=True)
    return copy_shared_mxfp4(codes, scales)


def _serial_mxfp4_input(moe, batch, hidden):
    from sglang.srt.model_executor.forward_mode import ForwardMode

    rows = getattr(batch, "uniform_mxfp4_extend_rows", 0)
    if rows not in (8192, 32768):
        return None
    source = getattr(hidden, MEGA_MOE_INPUT_TAG, None)
    m = getattr(moe, "shared_experts", None)
    up, down = getattr(m, "gate_up_proj", None), getattr(m, "down_proj", None)
    check = _valid_mxfp4_matrix
    dev = hidden.device
    if not (
        batch.forward_mode == ForwardMode.EXTEND
        and not torch.is_grad_enabled()
        and hidden.is_cuda
        and check(hidden, torch.bfloat16, rows, 5120, dev)
        and isinstance(source, tuple)
        and len(source) == 2
        and source[0] is not None
        and source[1] == rows
        and getattr(hidden, PPU_MHC_ROUTED_MXFP4_TAG, None) is None
        and getattr(hidden, "_ppu_mhc_shared_token_fp8", None) is None
        and type(m).__name__ == "DeepseekV2MLP"
        and type(up).__name__ == "MergedColumnParallelLinear"
        and type(down).__name__ == "RowParallelLinear"
        and type(m.act_fn).__name__ == "SiluAndMul"
        and m.swiglu_limit == 10.0
        and not m.use_fused_clamp_act_mul
        and up.tp_group is None
        and down.tp_group is None
        and up.parallel_group == down.parallel_group == "replicated"
        and not up.gather_output
        and not down.reduce_results
        and not down.use_dp_attention_reduce
        and not down.use_decode_attn_tp
        and down.input_is_parallel
        and up.bias is None
        and down.bias is None
        and type(up.quant_method).__name__
        == type(down.quant_method).__name__
        == "Mxfp4LinearMethod"
        and up.quant_method.supports_shared_mhc_mxfp4
        and not (m.allow_fused_down and hasattr(down, "weight_scale_inv"))
        and torch.cuda.get_device_properties(dev).multi_processor_count == 39
        and not any(
            module._forward_hooks or module._forward_pre_hooks
            for module in (m, up, down, m.act_fn)
        )
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and check(up.weight, torch.uint8, 2560, 4608, dev, transposed=True)
        and check(up.weight_scale, torch.uint16, 4608, 80, dev, transposed=True)
        and check(down.weight, torch.uint8, 1152, 5120, dev, transposed=True)
        and check(down.weight_scale, torch.uint16, 5120, 36, dev, transposed=True)
    ):
        return None
    # Only MegaMoeFp4Input.mark is eligible. Never look up or allocate a
    # symmetric buffer conditionally on a rank-local check.
    buf = source[0]
    if (
        getattr(buf, "num_max_tokens_per_rank", 0) < rows
        or not isinstance(getattr(buf, "x", None), torch.Tensor)
        or not isinstance(getattr(buf, "x_sf", None), torch.Tensor)
        or buf.x.ndim != 2
        or buf.x_sf.ndim != 4
        or min(buf.x_sf.shape[:2]) <= 0
    ):
        return None
    codes = buf.x[:rows]
    scales = buf.x_sf[0, 0, :rows]
    if check(scales, torch.uint8, rows, 160, dev):
        scales = scales.view(torch.uint16)
    if not (
        check(codes, torch.uint8, rows, 2560, dev)
        and check(scales, torch.uint16, rows, 80, dev)
    ):
        return None
    if rows in (8192,):
        # Per-tile repair from BF16, without a reduction to a host scalar.
        from sglang.srt.layers.quantization.ppu_shared_guard import (
            guarded_shared_mxfp4,
        )

        return guarded_shared_mxfp4(hidden, codes, scales)

    from sglang.srt.layers.quantization.ppu_shared_mxfp4_input import (
        copy_shared_mxfp4,
    )

    # DG does not clamp tiny groups to 1e-10 like downcast_to_mxfp4.
    # Each rank checks the scale range locally without changing collective order.
    lo, hi = torch.aminmax(scales.view(torch.uint8))
    if not bool(((lo >= 92) & (hi <= 253)).item()):
        return None
    return copy_shared_mxfp4(codes, scales, copy_codes=False)


def _try_serial_mxfp4_prefill(moe, batch, hidden):
    operand = _serial_mxfp4_input(moe, batch, hidden)
    if operand is None:
        return None
    rows, dev = hidden.shape[0], hidden.device
    check = _valid_mxfp4_matrix
    if not (
        type(operand).__name__ == "SharedMxfp4Input"
        and check(operand.codes, torch.uint8, rows, 2560, dev)
        and check(operand.scales, torch.uint16, rows, 80, dev, transposed=True)
    ):
        return None

    m = moe.shared_experts
    up, down = m.gate_up_proj, m.down_proj
    from sglang.kernels.ops.activation.silu_mul_quant import (
        silu_and_mul_post_quant_mxfp4_bf16_rne_long,
    )
    from sglang.srt.layers.quantization.mxfp4 import gemm_nt_f4f4bf16

    # Gate/Up finishes reading the buffer before routed dispatch on the same stream.
    gate_up, _ = up(operand)
    if not check(gate_up, torch.bfloat16, rows, 4608, dev):
        return None
    codes, scales = silu_and_mul_post_quant_mxfp4_bf16_rne_long(
        gate_up, m.swiglu_limit
    )
    if not (
        check(codes, torch.uint8, rows, 1152, dev)
        and check(scales, torch.uint16, rows, 36, dev, transposed=True)
    ):
        return None
    del gate_up
    out = torch.empty((rows, 5120), dtype=torch.bfloat16, device=dev)
    gemm_nt_f4f4bf16(codes, scales, down.weight.t(), down.weight_scale, None, out)
    return out


def ppu_mega_moe_mxfp4_target(moe: DeepseekV2MoE, rows: int, device: torch.device):
    from sglang.kernels.ops.layernorm.mhc_mega import supports_routed_mxfp4_fusion

    if (
        rows <= 0
        or rows > MAX_PPU_MHC_ROUTED_MXFP4_ROWS
        or not _is_sail
        or not supports_routed_mxfp4_fusion()
        or not get_moe_a2a_backend().is_megamoe()
        or not is_mega_moe_experts_ready(moe.experts)
        or _mega_moe_mma_type(moe.experts) != "mxf4xmxf4"
    ):
        return None
    buf = _mega_moe_buffer(moe)
    if rows > min(buf.num_max_tokens_per_rank, buf.x.shape[0]):
        return None
    y_fp4 = buf.x[:rows]
    if y_fp4.dtype != torch.uint8 or not y_fp4.is_contiguous():
        return None
    y_fp4_sf = torch.empty(
        (rows, moe.config.hidden_size // 64), dtype=torch.uint16, device=device
    )
    return buf, y_fp4, y_fp4_sf


def mega_moe_input_target(
    moe: DeepseekV2MoE, hidden_states: torch.Tensor, forward_batch
) -> Optional[MegaMoeInput | MegaMoeFp4Input]:
    # Reject foreign backends and unprepared experts before probing the MMA type:
    # packed-only expert layouts expose w13_weight_packed, not w13_weight.
    if not get_moe_a2a_backend().is_megamoe() or not is_mega_moe_experts_ready(
        moe.experts
    ):
        return None
    # MoeRowTransport scatters 1/attn_tp rows before the MoE and loses the tag,
    # so a direct-write target would only quantize discarded rows.
    if get_parallel().attn_tp_size > 1:
        return None
    mma_type = _mega_moe_mma_type(moe.experts)
    if _is_sail and mma_type == "mxf4xmxf4":
        # W4A4 consumes buf.x / buf.x_sf in place, so the MegaMHC boundary must
        # write them and the routed kernel skips mega_moe_pre_dispatch.
        from sglang.kernels.ops.layernorm.mhc_mega import mega_mhc_capabilities

        _, has_mxfp4 = mega_mhc_capabilities()
        if not (
            envs.SGLANG_OPT_DSV41_MEGA_MHC_ROUTED_MXFP4.get()
            and has_mxfp4
            and should_use_mega_gate(moe, hidden_states, forward_batch)
        ):
            return None
        buf = _mega_moe_buffer(moe)
        num_tokens = hidden_states.shape[0]
        if not 0 < num_tokens <= buf.num_max_tokens_per_rank:
            return None
        y_fp4 = buf.x[:num_tokens]
        y_fp4_sf = buf.x_sf[0, 0, :num_tokens]
        if not (y_fp4.is_contiguous() and y_fp4_sf.is_contiguous()):
            return None
        return MegaMoeFp4Input(buf, num_tokens, y_fp4, y_fp4_sf)
    if not (
        should_use_mega_gate(moe, hidden_states, forward_batch)
        and moe.mega_shared_l1_weights is not None
        and mma_type == "fp8xfp4"
    ):
        return None
    import deep_gemm

    buf = _mega_moe_buffer(moe)
    num_tokens = hidden_states.shape[0]
    x = buf.x[:num_tokens]
    if x.dtype != torch.float8_e4m3fn:
        x = x.view(torch.float8_e4m3fn)
    routed_sf = buf.x_sf[:num_tokens]
    if not routed_sf.is_contiguous():
        return None
    shared_block_m = deep_gemm.get_block_m_for_mega_moe(
        num_ranks=buf.group.size(),
        num_experts=buf.num_experts,
        num_max_tokens_per_rank=buf.num_max_tokens_per_rank,
        num_tokens=num_tokens,
        num_topk=buf.num_topk,
        mma_type=buf.mma_type,
        global_num_tokens=_mega_moe_global_tokens_hint(buf),
    )
    return MegaMoeInput(
        buf,
        num_tokens,
        x,
        routed_sf,
        buf.shared_l1_acts_sf[:num_tokens],
        shared_block_m,
    )


def _fp4_verify_batch_size(forward_batch, num_tokens: int) -> int:
    # Use the common captured tier, never a rank-local live request count.
    # Prefill and draft graphs can have the same number of rows.
    if (
        _is_sail
        and get_is_capture_mode()
        and forward_batch is not None
        and forward_batch.forward_mode.is_target_verify()
        and forward_batch.batch_size in (16, 32)
        and num_tokens == 4 * forward_batch.batch_size
    ):
        return forward_batch.batch_size
    return 0


def _stage_mega_gate(
    moe, hidden_states, forward_batch, input_ids_global, buf, use_ultra_ep, *, shared_overlap: bool
):
    if should_use_mega_gate(moe, hidden_states, forward_batch):
        import deep_gemm

        mma_type = _mega_moe_mma_type(moe.experts)
        # The gate may stage routes in the buffer only when the routed kernel
        # will skip pre-dispatch. SAIL W4A4 needs BOTH the routed activation
        # (MegaMHC wrote buf.x / buf.x_sf) and the routes in this buffer;
        # otherwise the regular router runs and pre-dispatch stages both.
        gate_buf = (
            buf
            if not use_ultra_ep
            and (
                mma_type == "fp8xfp4"
                or (
                    _is_sail
                    and mma_type == "mxf4xmxf4"
                    and _mega_moe_input_in_buffer(
                        hidden_states, buf, hidden_states.shape[0]
                    )
                )
            )
            else None
        )
        with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
            return run_mega_gate(
                moe,
                hidden_states,
                input_ids_global,
                gate_buf,
                forward_batch,
                shared_overlap=shared_overlap,
            )
    return None


def _run_mega_routed(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: Optional[ForwardBatch],
    input_ids_global: Optional[torch.Tensor],
    num_tokens: int,
    eplb_load_row: Optional[torch.Tensor] = None,
    use_ultra_ep: bool = False,
    staged_shared=None,
    shared_overlap: bool = False,
    prepared_gate=None,
) -> torch.Tensor:
    hidden_size = moe.config.hidden_size

    if prepared_gate is None:
        buf = _mega_moe_buffer(moe, use_ultra_ep=use_ultra_ep)
        routing = _stage_mega_gate(
            moe, hidden_states, forward_batch, input_ids_global, buf, use_ultra_ep,
            shared_overlap=shared_overlap,
        )
    else:
        buf, routing = prepared_gate

    if routing is not None:
        topk_ids = routing.topk_ids
        topk_weights = routing.topk_weights
        routed_scaling_factor = routing.routed_scaling_factor
    elif num_tokens > 0:
        router_logits = moe.gate(hidden_states, forward_batch=forward_batch)
        topk_kwargs = {"input_ids": input_ids_global} if moe.is_hash else {}
        if (
            not moe.is_hash
            and getattr(moe.gate, "e_score_correction_bias_vl", None) is not None
        ):
            topk_output = vision_topk(
                moe,
                router_logits,
                input_ids_global,
            )
        else:
            topk_output = moe.topk(
                hidden_states,
                router_logits,
                **topk_kwargs,
            )
        topk_ids = topk_output.topk_ids
        topk_weights = topk_output.topk_weights
    else:
        topk_ids = None
        topk_weights = None
    if routing is None:
        routed_scaling_factor = (
            1.0
            if moe.routed_scaling_factor_fused_in_topk
            else float(moe.routed_scaling_factor)
        )

    return run_mega_routed_experts(
        moe.experts,
        hidden_states,
        topk_ids,
        topk_weights,
        hidden_size=hidden_size,
        intermediate_size=moe.config.moe_intermediate_size,
        top_k=moe.config.num_experts_per_tok + moe.num_fused_shared_experts,
        num_tokens=num_tokens,
        activation_clamp=moe.experts.moe_runner_config.swiglu_limit,
        routed_scaling_factor=routed_scaling_factor,
        num_shared_experts=(
            0 if moe.mega_shared_l1_weights is None else moe.n_shared_experts
        ),
        shared_l1_weights=moe.mega_shared_l1_weights,
        shared_l2_weights=moe.mega_shared_l2_weights,
        routing_in_buffer=routing is not None and routing.in_buffer,
        buf=buf,
        eplb_load_row=eplb_load_row,
        use_ultra_ep=use_ultra_ep,
        staged_shared=staged_shared,
        verify_batch_size=_fp4_verify_batch_size(forward_batch, num_tokens),
    )


def _record_mega_moe_recv_counts(moe: DeepseekV2MoE):
    # Shared slots do not belong to the routed expert placement.
    if _device_sm == 90 or moe.num_fused_shared_experts:
        return nullcontext()
    mma_type = _mega_moe_mma_type(moe.experts)
    if mma_type != "fp8xfp4" and not (
        _is_sail
        and mma_type == "mxf4xmxf4"
        and not getattr(moe.topk, "is_draft", True)
        and _supports_fp4_recv_stats()
    ):
        return nullcontext()
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().moe_ep_group.device_group
    return get_global_expert_distribution_recorder().with_local_expert_recv_counts(
        num_experts=moe.experts.num_experts, ep_rank=group.rank(), ep_size=group.size()
    )


def run_mega_routed_experts(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: Optional[torch.Tensor],
    topk_weights: Optional[torch.Tensor],
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_tokens: int,
    activation_clamp: Optional[float] = None,
    routed_scaling_factor: float = 1.0,
    activation: str = "swiglu",
    activation_alpha: Optional[float] = None,
    num_shared_experts: int = 0,
    shared_l1_weights=None,
    shared_l2_weights=None,
    routing_in_buffer: bool = False,
    buf: Optional[SymmBuffer] = None,
    eplb_load_row: Optional[torch.Tensor] = None,
    use_ultra_ep: bool = False,
    staged_shared=None,
    verify_batch_size: int = 0,
) -> torch.Tensor:
    # Rows are this rank's tokens; the returned rows are fully combined.
    import deep_gemm

    from sglang.srt.runtime_context import get_parallel

    num_max_tokens_per_rank = (
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    )
    assert num_tokens <= num_max_tokens_per_rank, (
        f"mega MoE: num_tokens={num_tokens} exceeds cap "
        f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK="
        f"{num_max_tokens_per_rank}; raise the env var or lower "
        f"--cuda-graph-max-bs-decode / --chunked-prefill-size accordingly"
    )

    mma_type = _mega_moe_mma_type(experts)
    if _is_sail and activation == "swigluoai":
        activation = "swiglu_oai"
    if buf is None:
        buf = _get_mega_moe_symm_buffer(
            get_parallel().moe_ep_group.device_group,
            num_experts=experts.num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=top_k,
            hidden=hidden_size,
            intermediate_hidden=intermediate_size,
            num_shared_experts=num_shared_experts,
            mma_type=mma_type,
            activation=activation,
            ultra_ep_manager=getattr(experts, "_ultra_ep_manager", None),
            use_ultra_ep=use_ultra_ep,
        )

    topk_ids_dtype = torch.int64 if _is_sail else torch.int32
    if routing_in_buffer:
        assert (
            num_tokens > 0
            and _device_sm != 90
            and not use_ultra_ep
            and (mma_type == "fp8xfp4" or (_is_sail and mma_type == "mxf4xmxf4"))
        )
        if _is_sail and mma_type == "mxf4xmxf4":
            # Routing and routed activation must hit the same buffer/token rows;
            # a partial hit falls back to the regular router, never to a None.
            assert _mega_moe_input_in_buffer(hidden_states, buf, num_tokens)
        topk_ids_in = topk_weights_in = None
    elif num_tokens > 0:
        # UltraEP makes its own contiguous int64 copy for in-place rerouting.
        topk_ids_in = topk_ids if use_ultra_ep else topk_ids.to(topk_ids_dtype)
        topk_weights_in = topk_weights.to(torch.float32)
    else:
        topk_ids_in = hidden_states.new_empty((0, top_k), dtype=topk_ids_dtype)
        topk_weights_in = hidden_states.new_empty((0, top_k), dtype=torch.float32)

    preparation = None
    if use_ultra_ep:
        # Empty ranks still participate in placement and can receive work.
        assert not routing_in_buffer and eplb_load_row is None
        preparation = ultra_ep.prepare(experts, topk_ids_in)
        topk_ids_in = preparation.topk_ids

    if _device_sm == 90 and not _is_sail:
        return run_sm90_mega_routed(
            experts,
            hidden_states,
            topk_ids_in,
            topk_weights_in,
            buf,
            num_tokens,
            hidden_size=hidden_size,
            activation_clamp=activation_clamp,
            routed_scaling_factor=routed_scaling_factor,
        )

    # Both FP8 types go through the JIT pre-dispatch below, which folds the scale
    # in-kernel; scaling here as well would apply it twice.
    jit_pre_dispatch = not _is_sail and mma_type in ("fp8xfp4", "fp8xfp8")
    sail_fuse_topk_scale = (
        _is_sail
        and mma_type == "mxf4xmxf4"
        and bool(
            getattr(
                getattr(deep_gemm, "_C", None), "mega_moe_supports_topk_scale", False
            )
        )
    )
    if routed_scaling_factor != 1.0:
        assert not routing_in_buffer
        if not jit_pre_dispatch and not sail_fuse_topk_scale:
            topk_weights_in = topk_weights_in * routed_scaling_factor

    if isinstance(buf, TirxRoutedWorkspace):
        if (
            routing_in_buffer
            or activation_alpha is not None
            or any(w is not None for w in (shared_l1_weights, shared_l2_weights))
        ):
            raise ValueError(
                "TIRx W4A4 requires routed-only SwiGLU with explicit top-k"
            )
        return buf.forward(
            hidden_states,
            topk_ids_in,
            topk_weights_in,
            experts,
            eplb_load_row,
            activation_clamp,
        )

    if mma_type == SM80_INT8_MMA_TYPE:
        return run_sm80_mega_routed(
            experts,
            hidden_states,
            topk_ids_in,
            topk_weights_in,
            buf,
            num_tokens,
            hidden_size=hidden_size,
            activation=activation,
            activation_clamp=activation_clamp,
            activation_alpha=activation_alpha,
        )

    if _is_sail:
        global_num_tokens = (
            _sail_mxfp4_tokens_hint(buf, num_tokens)
            if mma_type == "mxf4xmxf4"
            else None
        )
    else:
        global_num_tokens = _mega_moe_global_tokens_hint(buf)
    mega_kwargs = {"recipe": (1, 1, 32)}
    if _is_sail:
        if not (
            mma_type == "mxf4xmxf4"
            and routing_in_buffer
            and _mega_moe_input_in_buffer(hidden_states, buf, num_tokens)
        ):
            mxfp4_tag = getattr(hidden_states, PPU_MHC_ROUTED_MXFP4_TAG, None)
            prequant_x_sf = (
                mxfp4_tag[2]
                if (
                    mxfp4_tag is not None
                    and mma_type == "mxf4xmxf4"
                    # UltraEP can share the activation workspace with its logical view.
                    and (
                        mxfp4_tag[0] is buf
                        or (
                            use_ultra_ep
                            and mxfp4_tag[0].x.data_ptr() == buf.x.data_ptr()
                        )
                    )
                    and mxfp4_tag[1] == num_tokens
                    and mxfp4_tag[2].dtype in (torch.uint8, torch.uint16)
                )
                else None
            )
            if prequant_x_sf is not None and prequant_x_sf.dtype == torch.uint16:
                prequant_x_sf = prequant_x_sf.view(torch.uint8)
            pre_kwargs = (
                {"prequant_x_sf": prequant_x_sf} if prequant_x_sf is not None else {}
            )
            if sail_fuse_topk_scale and routed_scaling_factor != 1.0:
                pre_kwargs["topk_scale"] = float(routed_scaling_factor)
            deep_gemm.mega_moe_pre_dispatch(
                hidden_states
                if prequant_x_sf is not None
                else hidden_states.contiguous(),
                topk_ids_in.contiguous(),
                topk_weights_in.contiguous(),
                buf.x,
                buf.x_sf,
                buf.topk_idx,
                buf.topk_weights,
                num_tokens=num_tokens,
                group_size=0 if mma_type == "fp8xfp8_channelwise" else 32,
                mma_type=_ppu_mega_moe_mma_type(mma_type),
                **pre_kwargs,
            )
        if mma_type != "mxf4xmxf4":
            mega_kwargs = {}
    elif mma_type == "nvfp4xnvfp4":
        # Per-token outer scales go to buf.x_scales; the kernel folds them with
        # the per-expert alphas in the L1 / L2 epilogues.
        deep_gemm.mega_moe_pre_dispatch(
            hidden_states,
            topk_ids_in,
            topk_weights_in,
            buf.x,
            buf.x_sf,
            buf.topk_idx,
            buf.topk_weights,
            num_tokens=num_tokens,
            group_size=16,
            mma_type=mma_type,
            buf_x_scales=buf.x_scales,
        )
        mega_kwargs = {
            "recipe": (1, 1, 16),
            "use_x_scales": True,
            "l1_alphas": experts.mega_l1_alphas,
            "l2_alphas": experts.mega_l2_alphas,
            "l2_act_scales": experts.mega_l2_act_scales,
        }
        if experts._mega_moe_trtllm_layout:
            mega_kwargs["weight_layout"] = "trtllm"
    elif mma_type == "mxf4xmxf4":
        # FP4 path goes through DeepGEMM's mega_moe_pre_dispatch which
        # handles the E2M1 packing variant. The jit implementation
        # only emits FP8.
        deep_gemm.mega_moe_pre_dispatch(
            hidden_states,
            topk_ids_in,
            topk_weights_in,
            buf.x,
            buf.x_sf,
            buf.topk_idx,
            buf.topk_weights,
            num_tokens=num_tokens,
            group_size=32,
            mma_type=_ppu_mega_moe_mma_type(mma_type) if _is_sail else mma_type,
        )
    else:
        shared_block_m = 0
        if shared_l1_weights is not None:
            shared_block_m = deep_gemm.get_block_m_for_mega_moe(
                num_ranks=buf.group.size(),
                num_experts=buf.num_experts,
                # DeepGEMM rounds the requested capacity up for its buffer.
                num_max_tokens_per_rank=buf.num_max_tokens_per_rank,
                # Match the non-null output allocation passed to DeepGEMM.
                num_tokens=max(num_tokens, 1),
                num_topk=buf.num_topk,
                mma_type=buf.mma_type,
                global_num_tokens=global_num_tokens,
            )
        if not (
            routing_in_buffer
            and _mega_moe_input_in_buffer(hidden_states, buf, num_tokens)
        ):
            mega_moe_pre_dispatch(
                hidden_states,
                buf.topk_idx if routing_in_buffer else topk_ids_in,
                buf.topk_weights if routing_in_buffer else topk_weights_in,
                buf.x,
                buf.x_sf,
                buf.topk_idx,
                buf.topk_weights,
                quant_group_size=32,
                shared_x_sf=(
                    buf.shared_l1_acts_sf if shared_l1_weights is not None else None
                ),
                shared_block_m=shared_block_m,
                copy_topk=not routing_in_buffer,
                topk_weight_scale=routed_scaling_factor,
            )

    if global_num_tokens is not None and (
        not _is_sail or _supports_sail_global_num_tokens()
    ):
        mega_kwargs["global_num_tokens"] = global_num_tokens
    if eplb_load_row is not None:
        mega_kwargs["cumulative_local_expert_recv_stats"] = eplb_load_row

    # Allocate at least one row so y has a non-null CUDA data_ptr;
    # the DeepGEMM tvm-ffi binding rejects nullptr in convert_to_torch_tensor().
    y = torch.empty(
        (num_tokens if _is_sail else max(num_tokens, 1), hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    kernel_kwargs = {
        "activation": activation,
        "activation_clamp": activation_clamp,
        "fast_math": True,
        **mega_kwargs,
    }
    if _is_sail and activation_alpha is not None:
        kernel_kwargs["activation_alpha"] = activation_alpha
    if not _is_sail:
        # PPU's fp4_fp4_mega_moe takes the shared experts outside the kernel.
        kernel_kwargs["shared_l1_weights"] = shared_l1_weights
        kernel_kwargs["shared_l2_weights"] = shared_l2_weights
    if preparation is not None:
        # Overlap the async weight pull with rerouting and pre-dispatch.
        preparation.weight_event.current_stream_wait()
        kernel_kwargs.update(preparation.kernel_kwargs)
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        if _is_sail:
            if (
                verify_batch_size
                and mma_type == "mxf4xmxf4"
                and not use_ultra_ep
                and staged_shared is None
                and buf.group.size() == 64
            ):
                kernel_kwargs["verify_batch_size"] = verify_batch_size
            kernel_name = {
                "mxf4xmxf4": "fp4_fp4_mega_moe",
                "fp8xmxfp4": "fp8_fp4_mega_moe",
                "bf16xmxfp4": "bf16_fp4_mega_moe",
                "fp8xfp8_channelwise": "fp8_fp8_mega_moe",
            }[mma_type]
            mega_moe_kernel = getattr(deep_gemm, kernel_name)
        else:
            mega_moe_kernel = deep_gemm.fp8_fp4_mega_moe
        if staged_shared is None or eplb_load_row is not None:
            mega_moe_kernel(
                y, experts.mega_l1_weights, experts.mega_l2_weights, buf, **kernel_kwargs
            )
        else:
            def launch():
                mega_moe_kernel(
                    y, experts.mega_l1_weights, experts.mega_l2_weights, buf, **kernel_kwargs
                )

            _run_staged_prefill(
                deep_gemm.set_mega_moe_phase_config, launch, staged_shared, hidden_states
            )
    return y[:num_tokens]


@functools.lru_cache(maxsize=1)
def _supports_sail_global_num_tokens() -> bool:
    # Older SAIL wheels lack the optional tiling hint.
    import deep_gemm

    try:
        return "global_num_tokens" in inspect.signature(
            deep_gemm.fp4_fp4_mega_moe
        ).parameters
    except (AttributeError, TypeError, ValueError):
        return False


def _sail_mxfp4_tokens_hint(buf, num_tokens: int) -> Optional[int]:
    # Even an idle input rank can receive expert work from the other ranks.
    # Use the group total for tiling only; pre-dispatch still needs local rows.
    counts = get_dp_global_num_tokens()
    if not counts or len(counts) < 2 or get_is_capture_mode():
        return None
    if not get_is_extend_in_batch() or is_dsa_enable_prefill_cp():
        return None
    parallel = get_parallel()
    # Both groups must span the full TP group, with no CP or SP sharding.
    if not (
        len(counts)
        == parallel.attn_dp_size
        == parallel.tp_size
        == parallel.moe_ep_size
        == buf.group.size()
    ):
        return None
    low, high = min(counts), max(counts)
    if (
        low < 0
        or low == high
        or high > buf.num_max_tokens_per_rank
        or counts[parallel.attn_dp_rank] != num_tokens
    ):
        return None
    return sum(counts)


def _mega_moe_global_tokens_hint(buf) -> Optional[int]:
    counts = get_dp_global_num_tokens()
    if not counts or buf.group.size() % len(counts) != 0:
        return None
    if get_is_capture_mode() or is_dsa_enable_prefill_cp():
        return None
    return min(int(sum(counts)), buf.group.size() * buf.num_max_tokens_per_rank)


def _interleave_mega_moe_gate_up(t: torch.Tensor, gran: int = 8) -> torch.Tensor:
    # Match DeepGEMM's L1 gate/up layouts. FP8 activations use contiguous
    # gran-8 chunks; packed MXFP4 activations use even/odd gran-16 chunks.
    num_groups, n, *rest = t.shape
    half = n // 2
    gate = t[:, :half].reshape(num_groups, half // gran, gran, *rest)
    up = t[:, half:].reshape(num_groups, half // gran, gran, *rest)
    if gran == 16:
        result = torch.cat(
            [gate[:, :, 0::2], up[:, :, 0::2], gate[:, :, 1::2], up[:, :, 1::2]],
            dim=2,
        ).reshape(num_groups, n, *rest)
    else:
        result = torch.stack([gate, up], dim=2).reshape(num_groups, n, *rest)
    return torch.empty_like(t).copy_(result)


def _transpose_mega_moe_sf_for_utccp(sf: torch.Tensor) -> torch.Tensor:
    num_groups, mn, packed_sf_k = sf.shape
    assert sf.dtype == torch.int and mn % 128 == 0
    result = (
        sf.reshape(num_groups, -1, 4, 32, packed_sf_k)
        .transpose(2, 3)
        .reshape(num_groups, mn, packed_sf_k)
    )
    return torch.empty_like(sf).copy_(result)


def _mega_moe_sf_as_fp32(sf: torch.Tensor) -> torch.Tensor:
    """Scale factor as fp32 multipliers, whatever form the quantizer left it in.

    MXFP4 experts carry fp32 per-32 scales; MXFP8 experts carry UE8M0 exponent
    bytes (``format_ue8m0``), which `transform_sf_into_required_layout` takes as
    fp32 powers of two.
    """
    if sf.dtype == torch.uint8:
        return (sf.to(torch.int32) << 23).view(torch.float32)
    return sf


def build_mega_moe_experts_weights(experts) -> None:
    if _use_amd_flydsl_mega_moe():
        from sglang.srt.layers.moe.mega_moe_flydsl import (
            build_mega_moe_experts_weights as build_flydsl_mega_moe_weights,
        )

        build_flydsl_mega_moe_weights(experts)
        return

    from deep_gemm import (
        transform_sf_into_required_layout,
    )

    if getattr(experts, "_mega_moe_weights_built", False):
        return

    mma_type = _mega_moe_mma_type(experts)
    w13 = experts.w13_weight.data
    w13_sf_fp32 = _mega_moe_sf_as_fp32(experts.w13_weight_scale_inv.data)
    w2 = experts.w2_weight.data
    w2_sf_fp32 = _mega_moe_sf_as_fp32(experts.w2_weight_scale_inv.data)

    num_groups, n1, packed_k1 = w13.shape
    # Packed E2M1 weights hold two K elements per byte; E4M3 holds one.
    k1 = packed_k1 * (1 if mma_type == "fp8xfp8" else 2)
    check_mega_moe_shapes(hidden=k1, intermediate=n1 // 2, mma_type=mma_type)
    _, n2, packed_k2 = w2.shape
    k2 = packed_k2 * (1 if mma_type == "fp8xfp8" else 2)

    w13_sf = transform_sf_into_required_layout(
        w13_sf_fp32,
        mn=n1,
        k=k1,
        recipe=(1, 32),
        num_groups=num_groups,
        disable_ue8m0_cast=False,
    )
    w2_sf = transform_sf_into_required_layout(
        w2_sf_fp32,
        mn=n2,
        k=k2,
        recipe=(1, 32),
        num_groups=num_groups,
        disable_ue8m0_cast=False,
    )

    # Build the interleaved L1 weight + scale once; share the weight buffer
    # between `w13_weight.data` (normal deep-ep path) and `mega_l1_weights[0]`
    # (mega moe path). Mega moe additionally needs a UTCCP-transposed scale;
    # the deep-ep path consumes the non-transposed interleaved scale and a
    # swizzle-aware activation kernel. L2 weight is untouched by the mega
    # transform, so the existing `w2_weight.data` is shared directly.
    gran = 16 if mma_type == "mxf4xmxf4" else 8
    w13_sf_interleaved = _interleave_mega_moe_gate_up(w13_sf, gran=gran)
    w13_sf_utccp = _transpose_mega_moe_sf_for_utccp(w13_sf_interleaved)
    w2_sf_utccp = _transpose_mega_moe_sf_for_utccp(w2_sf)
    w13_interleaved = _interleave_mega_moe_gate_up(w13, gran=gran)

    localize = _is_mega_moe_localization_enabled()
    mega_l1, mega_l2 = w13_interleaved, w2
    if localize:
        import deep_gemm

        # (domains, experts, N / domains, K) for the kernel; the parameters get the
        # expert-major view of the same memory.
        mega_l1, mega_l2 = deep_gemm.localize(mega_l1), deep_gemm.localize(mega_l2)
        w13_interleaved, w2 = mega_l1.transpose(0, 1), mega_l2.transpose(0, 1)
        experts._mega_moe_weights_localized = True

    experts.w13_weight.data = w13_interleaved
    experts.w2_weight.data = w2
    experts.w13_weight_scale_inv.data = w13_sf_interleaved
    experts.w2_weight_scale_inv.data = w2_sf
    experts.w13_weight_scale_inv.format_ue8m0 = True
    experts.w2_weight_scale_inv.format_ue8m0 = True

    experts.mega_l1_weights = (mega_l1, w13_sf_utccp)
    experts.mega_l2_weights = (mega_l2, w2_sf_utccp)
    # EPLB moves each expert's slice of every parameter, so the UTCCP copies
    # move with the scales they are transposed from.
    experts.register_parameter(
        "mega_w13_weight_scale_utccp",
        torch.nn.Parameter(w13_sf_utccp, requires_grad=False),
    )
    experts.register_parameter(
        "mega_w2_weight_scale_utccp",
        torch.nn.Parameter(w2_sf_utccp, requires_grad=False),
    )

    experts._mega_moe_weights_built = True
    if localize:
        del w13, w13_sf, w13_sf_fp32, w2_sf_fp32
        torch.cuda.empty_cache()


def build_mega_moe_shared_weights(
    shared_experts,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    from deep_gemm import transform_weights_for_mega_moe

    gate_up_proj, down_proj = shared_experts.gate_up_proj, shared_experts.down_proj
    # L1 is copied interleaved (2*moe_intermediate*hidden FP8 bytes per layer).
    # Without localization the original stays for the forward_normal fallback
    # above the token cap; with it, both originals are freed below.
    l1, l2 = transform_weights_for_mega_moe(
        (gate_up_proj.weight.data, _transform_mega_moe_shared_sf(gate_up_proj)),
        (down_proj.weight.data, _transform_mega_moe_shared_sf(down_proj)),
    )
    if _is_mega_moe_localization_enabled():
        import deep_gemm

        l1 = (deep_gemm.localize(l1[0]), l1[1])
        l2 = (deep_gemm.localize(l2[0]), l2[1])
        gate_up_proj.weight.data = gate_up_proj.weight.data.new_empty(0)
        down_proj.weight.data = down_proj.weight.data.new_empty(0)
        torch.cuda.empty_cache()
    return l1, l2


def _is_mega_moe_localization_enabled() -> bool:
    return envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE.get() and _device_sm in [
        100,
        103,
        107,
    ]


def _transform_mega_moe_shared_sf(linear) -> torch.Tensor:
    from deep_gemm import transform_sf_into_required_layout

    from sglang.srt.layers.quantization.fp8_utils import inverse_transform_scale_ue8m0

    n, k = linear.weight.shape
    sf = linear.weight_scale_inv.data
    if sf.dtype == torch.int32:
        # Requantized for the DeepGEMM linear runner.
        sf = inverse_transform_scale_ue8m0(sf, mn=n)[:, : k // 128]
        block_m, block_k = 128, 128
    else:
        block_m, block_k = linear.quant_method.quant_config.weight_block_size
    sf = sf.repeat_interleave(block_k // 32, dim=-1)
    if block_m == 128:
        return transform_sf_into_required_layout(
            sf, mn=n, k=k, recipe=(128, 32), disable_ue8m0_cast=False
        )
    if block_m != 1:
        sf = sf.repeat_interleave(block_m, dim=0)
    return transform_sf_into_required_layout(
        sf.unsqueeze(0).contiguous(),
        mn=n,
        k=k,
        recipe=(1, 32),
        num_groups=1,
        disable_ue8m0_cast=False,
    ).squeeze(0)


def build_mega_moe_fp8_block_experts_weights(experts, chunk: int = 16) -> None:
    from deep_gemm import transform_sf_into_required_layout
    from deep_gemm.utils import per_token_cast_to_fp8

    if getattr(experts, "_mega_moe_weights_built", False):
        return
    if chunk <= 0:
        raise ValueError("MegaMoE FP8 weight conversion requires a positive chunk")
    check_mega_moe_shapes(
        hidden=experts.w13_weight.shape[-1],
        intermediate=experts.w13_weight.shape[1] // 2,
        mma_type="fp8xfp8",
    )

    def to_mxfp8(weight, scale_inv, block):
        num_groups, n, k = weight.shape
        out = torch.empty_like(weight)
        sf = torch.empty(
            (num_groups, n, k // 32), dtype=torch.float32, device=weight.device
        )
        for start in range(0, num_groups, chunk):
            end = min(start + chunk, num_groups)
            scale = scale_inv[start:end].repeat_interleave(block[0], dim=1)[:, :n]
            scale = scale.repeat_interleave(block[1], dim=2)[:, :, :k]
            dequant = weight[start:end].float() * scale
            for g in range(end - start):
                out[start + g], sf[start + g] = per_token_cast_to_fp8(
                    dequant[g], use_ue8m0=True, gran_k=32
                )
            del dequant, scale
        packed = transform_sf_into_required_layout(
            sf,
            mn=n,
            k=k,
            recipe=(1, 32),
            num_groups=num_groups,
            disable_ue8m0_cast=False,
        )
        return out, packed

    block = experts.quant_method.quant_config.weight_block_size
    w13, w13_sf = to_mxfp8(
        experts.w13_weight.data, experts.w13_weight_scale_inv.data, block
    )
    w2, w2_sf = to_mxfp8(
        experts.w2_weight.data, experts.w2_weight_scale_inv.data, block
    )
    w13_interleaved = _interleave_mega_moe_gate_up(w13, gran=8)
    w13_sf_interleaved = _interleave_mega_moe_gate_up(w13_sf, gran=8)
    w13_sf_utccp = _transpose_mega_moe_sf_for_utccp(w13_sf_interleaved)
    w2_sf_utccp = _transpose_mega_moe_sf_for_utccp(w2_sf)
    localize = _is_mega_moe_localization_enabled()
    mega_l1, mega_l2 = w13_interleaved, w2
    if localize:
        import deep_gemm

        mega_l1, mega_l2 = deep_gemm.localize(mega_l1), deep_gemm.localize(mega_l2)
        w13_interleaved, w2 = mega_l1.transpose(0, 1), mega_l2.transpose(0, 1)
        experts._mega_moe_weights_localized = True

    experts.w13_weight.data = w13_interleaved
    experts.w2_weight.data = w2
    experts.w13_weight_scale_inv.data = w13_sf_interleaved
    experts.w2_weight_scale_inv.data = w2_sf
    experts.w13_weight_scale_inv.format_ue8m0 = True
    experts.w2_weight_scale_inv.format_ue8m0 = True
    experts.mega_l1_weights = (mega_l1, w13_sf_utccp)
    experts.mega_l2_weights = (mega_l2, w2_sf_utccp)
    # Register the UTCCP copy so EPLB moves it with the untransposed scales.
    experts.register_parameter(
        "mega_w13_weight_scale_utccp",
        torch.nn.Parameter(w13_sf_utccp, requires_grad=False),
    )
    experts.register_parameter(
        "mega_w2_weight_scale_utccp",
        torch.nn.Parameter(w2_sf_utccp, requires_grad=False),
    )
    experts.mega_moe_mma_type = "fp8xfp8"
    experts._mega_moe_weights_built = True
    if localize:
        del w13, w13_sf, w13_sf_interleaved
        torch.cuda.empty_cache()


def forward_mega_moe_local_experts(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    group,
    activation_clamp: Optional[float],
) -> torch.Tensor:
    import deep_gemm

    if not is_mega_moe_experts_ready(experts):
        raise ValueError("Step5 local MegaMoE weights are not supported on this device")
    if group.size() != 1 or experts.num_fused_shared_experts != 0:
        raise ValueError(
            "Step5 local MegaMoE requires a singleton MoE TP group and separate shared experts"
        )
    num_tokens, hidden_size = hidden_states.shape
    num_local = experts._num_local_routed
    expert_offset = experts._expert_storage_rank * num_local
    mma_type = _mega_moe_mma_type(experts)
    activation = (
        "swiglu_step"
        if _is_sail
        and mma_type == "mxf4xmxf4"
        and experts.moe_runner_config.silu_clamp_mode == "post"
        else "swiglu"
    )
    cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    if cap <= 0:
        raise ValueError("MegaMoE local experts require a positive token capacity")
    if num_tokens > cap:
        return torch.cat(
            [
                forward_mega_moe_local_experts(
                    experts,
                    hidden_states[start : start + cap],
                    topk_ids[start : start + cap],
                    topk_weights[start : start + cap],
                    group=group,
                    activation_clamp=activation_clamp,
                )
                for start in range(0, num_tokens, cap)
            ]
        )
    buf = _get_mega_moe_symm_buffer(
        group,
        num_experts=num_local,
        num_max_tokens_per_rank=cap,
        num_topk=topk_ids.shape[1],
        hidden=hidden_size,
        intermediate_hidden=experts.intermediate_size_per_partition,
        mma_type=mma_type,
        activation=activation,
    )
    if is_sail() or _device_sm == 90:
        # Use the PPU/SM90 dispatch ABI and filter IDs by the actual storage shard.
        local_ids = topk_ids.to(torch.int64) - expert_offset
        local_ids = torch.where(
            (local_ids >= 0) & (local_ids < num_local), local_ids, -1
        )
        return run_mega_routed_experts(
            experts,
            hidden_states,
            local_ids,
            topk_weights,
            hidden_size=hidden_size,
            intermediate_size=experts.intermediate_size_per_partition,
            top_k=topk_ids.shape[1],
            num_tokens=num_tokens,
            activation_clamp=activation_clamp,
            activation=activation,
            buf=buf,
        )
    mega_moe_pre_dispatch(
        hidden_states,
        topk_ids.to(torch.int32),
        topk_weights.to(torch.float32),
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        quant_group_size=32,
        expert_offset=expert_offset,
        num_local_experts=num_local,
    )
    y = torch.empty(
        (max(num_tokens, 1), hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        deep_gemm.fp8_fp4_mega_moe(
            y,
            experts.mega_l1_weights,
            experts.mega_l2_weights,
            buf,
            recipe=(1, 1, 32),
            activation="swiglu",
            activation_clamp=activation_clamp,
            fast_math=True,
        )
    return y[:num_tokens]
