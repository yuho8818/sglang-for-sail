from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


@pytest.mark.parametrize("decode_fp8", [False, True])
@pytest.mark.parametrize("prefill_fp8", [False, True])
def test_mega_decode_fp8_dispatch_is_independent(monkeypatch, decode_fp8, prefill_fp8):
    from sglang.kernels.ops import attention
    from sglang.srt.layers.attention import deepseek_v4_backend as base
    from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
        DeepseekV4MegaAttnBackend,
    )
    from sglang.srt.model_executor.forward_mode import ForwardMode

    monkeypatch.setenv("SGLANG_OPT_DSV41_MEGA_FP8_PREFILL", str(int(prefill_fp8)))
    monkeypatch.setattr(base, "is_cp_active", lambda _: False)
    monkeypatch.setattr(base, "get_platform", lambda: SimpleNamespace(is_sm120=False))
    backend = object.__new__(DeepseekV4MegaAttnBackend)
    backend.token_to_kv_pool = SimpleNamespace(
        uniform_fp8=decode_fp8, get_extra_key_bytes_per_token=lambda _: 288
    )
    backend.forward_metadata = SimpleNamespace(late_layer_tail=None)
    backend.trtllm_attn = False
    backend.softmax_scale = 1.0
    backend._swa_interleaved = True

    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND, seq_lens_cpu=torch.tensor([65536])
    )
    args = dict(
        q=torch.empty(1, 64, 512),
        swa_k_cache=torch.empty(1, 1, 1, 512 if decode_fp8 else 528),
        swa_page_indices=None,
        positions=None,
        cos_sin_cache=None,
        attn_sink=None,
        swa_topk_lengths=None,
        extra_k_cache=None,
        extra_indices=None,
        extra_topk_lengths=None,
        forward_batch=batch,
        compress_ratio=0,
    )
    with (
        base.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(decode_fp8),
        base.envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.override(False),
        mock.patch.object(attention, "flash_mla_interface", create=True) as api,
    ):
        assert backend._use_sparse_prefill(batch, num_qo_tokens=1) is decode_fp8
        if decode_fp8:
            # Even if a compressed layer makes paged Prefill profitable, the
            # 512-byte cache must remain on the sparse gather path.
            assert not backend._mega_paged_prefill(
                batch, num_qo_tokens=128, layer_id=0, compress_ratio=1, num_heads=64
            )
            with pytest.raises(NotImplementedError, match="requires sparse Prefill"):
                backend._forward_mega_decode(**args)
            api.flash_mla_mega_decode.assert_not_called()

        api.flash_mla_mega_decode.return_value = (None, None, None)
        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
            batch.forward_mode = mode
            assert not backend._use_sparse_prefill(batch, num_qo_tokens=1)
            backend._forward_mega_decode(**args)
            assert (
                api.flash_mla_mega_decode.call_args.kwargs["use_fp8_compute"]
                is decode_fp8
            )


@pytest.mark.parametrize("rows,ratio", [(1, 0), (131, 1), (4097, 2), (32769, 2)])
def test_rotated_prefill_uses_consumer_metadata(rows, ratio):
    from sglang.kernels.ops import attention
    from sglang.srt.layers.attention import deepseek_v4_mega_backend as mega
    from sglang.srt.model_executor.forward_mode import ForwardMode

    backend = object.__new__(mega.DeepseekV4MegaAttnBackend)
    backend.trtllm_attn = backend.is_dspark_draft = False
    backend.is_dsv41 = True
    core = object.__new__(mega.DSV4AttnMetadata)
    core.positions_casual = torch.arange(17, 17 + rows + 3, dtype=torch.int32)
    raw = torch.empty((rows, 512), dtype=torch.int32, device="meta")
    core.c1_sparse_raw_indices = core.c2_sparse_raw_indices = raw
    backend.forward_metadata = SimpleNamespace(core_attn_metadata=core)
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
    positions = backend.native_q_projection_positions
    with (
        mega.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(False),
        mega.envs.SGLANG_OPT_DSV41_MEGA_FP8_PREFILL.override(True),
        mock.patch.object(
            mega,
            "get_platform",
            return_value=SimpleNamespace(is_sail=True, device_sm=89),
        ),
        mock.patch.object(backend, "_use_sparse_prefill", return_value=True) as sparse,
        mock.patch.object(attention, "flash_mla_interface", create=True) as api,
    ):
        pos = positions(batch, 0, ratio, rows)
        assert pos.data_ptr() == core.positions.data_ptr()
        assert torch.equal(pos, core.positions[:rows])
        api.supports_native_fp8_rotated_prefill.assert_called_once_with(
            640 if ratio else 128
        )
        sparse.return_value = False
        assert positions(batch, 0, ratio, rows) is None
        sparse.return_value = True
        api.supports_native_fp8_rotated_prefill.return_value = False
        assert positions(batch, 0, ratio, rows) is None
        api.supports_native_fp8_rotated_prefill.return_value = True
        with mega.envs.SGLANG_OPT_DSV41_MEGA_FP8_PREFILL.override(False):
            assert positions(batch, 0, ratio, rows) is None
        core.c1_sparse_raw_indices = torch.empty((rows, 2049), device="meta")
        assert positions(batch, 0, 1, rows) is None
        core.c1_sparse_raw_indices = None
        assert positions(batch, 0, 1, rows) is None
        core.positions_casual = core.positions.long()
        assert positions(batch, 0, 0, rows) is None


def test_sail_prefill_passes_rotated_query_as_a_view():
    from sglang.srt.hardware_backend.sail.attention import flash_mla

    q = torch.empty((17, 64, 512), dtype=torch.float8_e4m3fn)
    with mock.patch.object(flash_mla, "_load_mega") as load:
        mega = load.return_value
        args = (q, q[:, :1], None, None, None, 1.0)
        flash_mla.flash_mla_mega_prefill(*args, fp8_compute=True)
        kwargs = mega.prefill.call_args.kwargs
        assert kwargs["q"].shape == (17, 32, 64, 16)
        assert kwargs["q"].data_ptr() == q.data_ptr()
        assert kwargs["n_wv_group"] == 8
        mega.NATIVE_FP8_ROTATED_PREFILL = False
        with pytest.raises(ValueError, match="Rotated Q"):
            flash_mla.flash_mla_mega_prefill(*args, fp8_compute=True)
        flash_mla.flash_mla_mega_prefill(q.bfloat16(), *args[1:], fp8_compute=True)
        assert mega.prefill.call_args.kwargs["q"].shape == (17, 64, 512)


@pytest.mark.parametrize("ratio", [0, 1])
def test_fused_packet_qkv_matches_fixed_verify_rows(ratio):
    from sglang.kernels.ops import attention
    from sglang.srt.layers.attention import deepseek_v4_mega_backend as mega
    from sglang.srt.model_executor.forward_mode import ForwardMode

    backend = object.__new__(mega.DeepseekV4MegaAttnBackend)
    backend.trtllm_attn = backend.is_dspark_draft = False
    cache = torch.empty((2, 512 * 64), device="meta")
    backend.token_to_kv_pool = SimpleNamespace(
        uniform_fp8=True,
        get_swa_key_buffer_radix=lambda _: cache,
        get_swa_key_bytes_per_token=lambda: 512,
        get_swa_key_page_size=lambda: 64,
        get_extra_key_buffer=lambda _: cache,
        get_extra_key_bytes_per_token=lambda _: 512,
        get_extra_key_page_size=lambda _: 64,
    )
    core = object.__new__(mega.DSV4AttnMetadata)
    core.swa_page_indices = torch.empty((1024, 128), device="meta")
    core.c1_sparse_page_indices = torch.empty((1024, 512), device="meta")
    backend.forward_metadata = SimpleNamespace(core_attn_metadata=core)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY, ragged_verify_layout=None
    )
    pos = backend.native_q_projection_positions
    with (
        mega.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(True),
        mock.patch.object(attention, "flash_mla_interface", create=True) as api,
    ):
        api.supports_native_fp8_rotated_query.return_value = True
        for rows in (32, 64, 128, 256, 512, 1024):
            core.positions_casual = torch.arange(rows, dtype=torch.int32)
            assert pos(batch, 0, ratio, rows, fused_qkv=True) is (
                core.positions if rows in (128, 256, 512) else None
            )
            assert pos(batch, 0, ratio, rows) is (
                core.positions if rows == 1024 else None
            )
        core.positions_casual = torch.arange(128, dtype=torch.int32)
        batch.ragged_verify_layout = object()
        assert pos(batch, 0, ratio, 128, fused_qkv=True) is None
        batch.ragged_verify_layout = None
        batch.forward_mode = ForwardMode.DECODE
        assert pos(batch, 0, ratio, 128, fused_qkv=True) is None
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        api.supports_native_fp8_rotated_query.return_value = False
        assert pos(batch, 0, ratio, 128, fused_qkv=True) is None


@pytest.mark.parametrize("rows,ratio", [(4096, 1), (4225, 2)])
def test_indexed_packet_prefill_selects_q_dtype_before_kv_store(rows, ratio):
    from sglang.kernels.ops import attention
    from sglang.srt.layers.attention import deepseek_v4_mega_backend as mega
    from sglang.srt.model_executor.forward_mode import ForwardMode

    backend = object.__new__(mega.DeepseekV4MegaAttnBackend)
    backend.trtllm_attn = backend.is_dspark_draft = False
    backend.is_dsv41 = True
    core = object.__new__(mega.DSV4AttnMetadata)
    core.positions_casual = torch.arange(rows + 3, dtype=torch.int32)
    raw = torch.empty((rows, 512), dtype=torch.int32, device="meta")
    core.c1_sparse_raw_indices = core.c2_sparse_raw_indices = raw
    backend.forward_metadata = SimpleNamespace(
        core_attn_metadata=core, late_layer_tail=None
    )
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, ragged_verify_layout=None)

    def plan(n=rows, r=ratio):
        return backend.q_projection_plan(batch, 0, r, n, fused_qkv=True)

    with (
        mega.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(True),
        mega.envs.SGLANG_OPT_DSV41_MEGA_FP8_PREFILL.override(True),
        mock.patch.object(
            mega,
            "get_platform",
            return_value=SimpleNamespace(is_sail=True, device_sm=89),
        ),
        mock.patch.object(backend, "_use_sparse_prefill", return_value=True) as sparse,
        mock.patch.object(attention, "flash_mla_interface", create=True) as api,
    ):
        assert plan(4095) is None
        assert plan(r=0) is None
        assert plan(rows + 4) is None
        positions, dtype = plan()
        assert dtype == torch.float8_e4m3fn
        assert torch.equal(positions, core.positions[:rows])
        api.supports_native_fp8_rotated_prefill.assert_called_once_with(640)
        api.supports_native_fp8_rotated_prefill.return_value = False
        assert plan()[1] == torch.bfloat16
        assert backend.native_q_projection_positions(batch, 0, ratio, rows) is None
        with mega.envs.SGLANG_OPT_DSV41_MEGA_FP8_PREFILL.override(False):
            assert plan() is None
        with mega.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(False):
            assert plan() is None
        sparse.return_value = False
        assert plan() is None
        sparse.return_value = True
        backend.forward_metadata.late_layer_tail = object()
        assert plan() is None
        backend.forward_metadata.late_layer_tail = None
        for mode in (ForwardMode.MIXED, ForwardMode.TARGET_VERIFY, ForwardMode.DECODE):
            batch.forward_mode = mode
            assert plan() is None
        batch.forward_mode = ForwardMode.EXTEND
        core.c1_sparse_raw_indices = torch.empty((rows, 2049), device="meta")
        assert plan(r=1) is None
        core.c1_sparse_raw_indices = None
        assert plan(r=1) is None
