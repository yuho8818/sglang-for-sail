"""Check Draft WQ-A/WKV dispatch without allocating device weights."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.models import deepseek_v4_dspark as ds
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


@pytest.mark.parametrize("cu", [36, 39, 40])
@pytest.mark.parametrize("rows", [24, 48, 96, 192, 384, 768, 385])
@pytest.mark.parametrize(
    ("uniform_fp8", "layout", "supports_layout"),
    [
        (True, ds.KVLayout.V4, True),
        (False, ds.KVLayout.V4, True),
        (False, ds.KVLayout.V41_NEW, True),
        (False, ds.KVLayout.V41_FP4_NEW, False),
    ],
)
def test_joint_qkva_dispatch(cu, rows, uniform_fp8, layout, supports_layout):
    activation = Mock(shape=(rows, 5120), dtype=torch.bfloat16, is_cuda=True, ndim=2)
    activation.new_empty.side_effect = lambda shape: torch.empty(shape, device="meta")
    layer = SimpleNamespace(_joint_qkva_enabled=True, _joint_qkva_weight=object())
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: True))
    pool = SimpleNamespace(uniform_fp8=uniform_fp8, kv_layout=layout)
    gemm = Mock()
    props = SimpleNamespace(multi_processor_count=cu)
    with (
        patch.object(ds, "is_unified_kv_triton", return_value=False),
        patch.object(ds, "ENABLE_JIT_DEEPGEMM", True),
        patch.object(ds.envs.SGLANG_SAIL_DEEPGEMM_DENSE, "get", return_value=True),
        patch.object(torch.cuda, "get_device_properties", return_value=props),
        patch.dict(sys.modules, {"deep_gemm": gemm}),
        patch("sglang.kernels.ops.quantization.fp8_kernel.sglang_per_token_quant_fp8"),
    ):
        result = ds.DSparkAttention._joint_qkva(layer, activation, batch, pool)
    if supports_layout and (
        (cu == 39 and rows in (96, 192, 384, 768)) or (cu == 36 and rows == 192)
    ):
        gemm.fp8_gemm_nt.assert_called_once()
        assert ("configs" in gemm.fp8_gemm_nt.call_args.kwargs) == (rows == 192)
        assert [tuple(x.shape) for x in result] == [(rows, 1280), (rows, 512)]
    else:
        gemm.fp8_gemm_nt.assert_not_called()
        assert result is None


def test_joint_qkva_feeds_mega_wv_o_without_requantizing(monkeypatch):
    from sglang.srt.layers import ppu_dspark_wv_o
    from sglang.srt.model_executor import forward_context

    x = torch.empty((192, 5120), dtype=torch.bfloat16)
    pos = torch.arange(192)
    q_a, kv, q = (torch.empty(1, dtype=torch.bfloat16) for _ in range(3))
    pool = SimpleNamespace(uniform_fp8=True)
    backend = object()
    mode = SimpleNamespace(is_idle=lambda: False, is_target_verify=lambda: True)
    batch = SimpleNamespace(forward_mode=mode, batch_size=64)
    attn = SimpleNamespace(
        alt_streams=None,
        q_head_norm=False,
        n_local_heads=64,
        head_dim=512,
        rope_head_dim=64,
        draft_mega_wv=object(),
        draft_mega_q_b=object(),
        _draft_mega_rows=(192,),
        attn_sink=object(),
        _joint_qkva=Mock(return_value=(q_a, kv)),
        _compute_q=Mock(return_value=q),
        kv_proj_only=Mock(),
        _store_block_kv=Mock(),
    )
    result = object()
    mega_wv_o = Mock(return_value=result)
    monkeypatch.setattr(ppu_dspark_wv_o, "try_draft_mega_wv_o", mega_wv_o)
    monkeypatch.setattr(ds, "_is_sail", True)
    monkeypatch.setattr(ds, "_resolve_dspark_pool", lambda: pool)
    monkeypatch.setattr(forward_context, "get_attn_backend", lambda: backend)
    assert ds.DSparkAttention.forward(attn, pos, x, batch) is result
    attn._joint_qkva.assert_called_once_with(x, batch, pool)
    attn.kv_proj_only.assert_not_called()
    assert attn._compute_q.call_args.kwargs["projected_q"] is q_a
    assert attn._compute_q.call_args.kwargs["use_mega"]
    assert attn._store_block_kv.call_args.kwargs["kv"] is kv
    mega_wv_o.assert_called_once_with(attn, backend, pool, q, pos, attn.attn_sink)


def test_standalone_fp8_tile_requires_compatible_projection(monkeypatch):
    from sglang.srt.layers.quantization import fp8_utils

    monkeypatch.setattr(fp8_utils, "is_per_token_fp8_linear", lambda _: True)
    gemm = Mock()
    activations = torch.empty((192, 1280), dtype=torch.bfloat16, device="meta")
    weights = SimpleNamespace(
        weight=torch.empty((1280, 32768), device="meta"), weight_scale=object()
    )
    tile = (192, 256, 128, 48, 64, 3)
    project = ds.DSparkAttention._run_draft_fp8_projection
    with (
        patch.dict(sys.modules, {"deep_gemm": gemm}),
        patch("sglang.kernels.ops.quantization.fp8_kernel.sglang_per_token_quant_fp8"),
    ):
        assert project(None, weights, activations[:191], (32768, 1280), tile) is None
        gemm.fp8_gemm_nt.assert_not_called()
        out = project(None, weights, activations, (32768, 1280), tile)
        assert out.shape == (192, 32768)
        assert gemm.fp8_gemm_nt.call_args.kwargs["configs"] == (36, *tile, (0, 0, 0))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
