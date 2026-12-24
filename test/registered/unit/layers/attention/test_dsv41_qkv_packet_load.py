"""CPU regression for the packet Q-B load and ABI."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.layers import ppu_dsv41_qkv as qkv
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_v4 import MQALayer
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")


def test_verify_packet_has_private_combined_weights_and_stable_reload(monkeypatch):
    packet = Mock()
    monkeypatch.setitem(
        sys.modules,
        "deep_gemm",
        SimpleNamespace(
            experimental=SimpleNamespace(v41f_qkv_lora_uniform_fp8_packet_q_b=packet)
        ),
    )
    # Preserve the real stride/scale contract with small test tensors.
    monkeypatch.setattr(qkv, "_MAIN_Q", 16)
    monkeypatch.setattr(qkv, "_INDEX_Q", 8)
    monkeypatch.setattr(qkv, "_LORA", 16)
    monkeypatch.setattr(qkv, "W8A8Fp8LinearMethod", SimpleNamespace)

    def linear(data, *, transposed=False, cols=16):
        w = torch.full((len(data), cols), data[0], dtype=torch.uint8)
        weight = w.view(torch.float8_e4m3fn)
        return SimpleNamespace(
            weight=weight.t() if transposed else weight,
            weight_scale=torch.tensor(data, dtype=torch.float32).view(-1, 1),
            bias=None,
            quant_method=SimpleNamespace(),
        )

    # Main Q already has #862's packet layout; Indexer Q may be K,N.
    main, index = (
        linear(list(range(1, 17))),
        linear(list(range(51, 59)), transposed=True),
    )
    main.mega_q_b_project = Mock()
    attn = SimpleNamespace(
        wq_b=main,
        wqkv_a=linear([1] * 1792, cols=5120),
        _v41f_channel_weight=MQALayer._v41f_channel_weight,
        is_dsv41=True,
        fuse_wqa_wkv=True,
        mega_wq_b_permuted=True,
        q_head_norm=False,
        attn_tp_size=1,
        n_local_heads=64,
        compress_ratio=1,
        indexer=SimpleNamespace(
            n_local_heads=32, n_heads=32, index_head_dim=128, use_int8=False, wq_b=index
        ),
    )
    main_pointer, index_pointer = main.weight.data_ptr(), index.weight.data_ptr()
    qkv.prepare_packet_qkv(attn)
    api, _, (weights, scale) = attn._packet_qkv_weights
    assert api is packet
    assert weights.data_ptr() not in (main_pointer, index_pointer)
    torch.testing.assert_close(
        weights[:16].view(torch.uint8), main.weight.view(torch.uint8)
    )
    torch.testing.assert_close(
        weights[16:].view(torch.uint8), index.weight.t().view(torch.uint8)
    )
    torch.testing.assert_close(
        scale, torch.cat((main.weight_scale, index.weight_scale))
    )
    index.weight_scale.fill_(2)
    qkv.prepare_packet_qkv(attn)
    assert attn._packet_qkv_weights[2][0] is weights
    assert attn._packet_qkv_weights[2][1] is scale
    assert (main.weight.data_ptr(), index.weight.data_ptr()) == (
        main_pointer,
        index_pointer,
    )
    torch.testing.assert_close(scale[16:], index.weight_scale)


@pytest.mark.parametrize(
    "mode,rows,dtype",
    [
        (ForwardMode.TARGET_VERIFY, 128, torch.float8_e4m3fn),
        (ForwardMode.TARGET_VERIFY, 256, torch.float8_e4m3fn),
        (ForwardMode.TARGET_VERIFY, 512, torch.float8_e4m3fn),
        (ForwardMode.EXTEND, 4096, torch.float8_e4m3fn),
        (ForwardMode.EXTEND, 4225, torch.bfloat16),
    ],
)
def test_packet_uses_consumer_positions_and_separate_indexer_q(
    monkeypatch, mode, rows, dtype
):
    packet = Mock()
    norm = torch.ones(1280, dtype=torch.bfloat16)
    attn = SimpleNamespace(
        _packet_qkv_weights=(packet, (norm, norm), (norm, norm)),
        layer_id=2,
        compress_ratio=1,
        q_norm=SimpleNamespace(weight=norm),
        kv_norm=SimpleNamespace(weight=norm[:512]),
        mega_cos_sin_cache=torch.zeros(1, 64),
        indexer=object(),
        eps=1e-6,
    )
    x = torch.empty(rows, 5120, dtype=torch.bfloat16)
    quant = Mock(return_value=(object(), object()))
    monkeypatch.setattr(qkv, "sglang_per_token_quant_fp8", quant)
    positions = torch.arange(rows, dtype=torch.int32)
    slots = torch.arange(rows, dtype=torch.int64)
    backend = SimpleNamespace(
        q_projection_plan=Mock(return_value=(positions, dtype)),
        get_swa_out_cache_loc=Mock(return_value=slots),
    )
    cache = torch.empty(2, 16 * 512, dtype=torch.float8_e4m3fn)
    pool = SimpleNamespace(
        uniform_fp8=True,
        request_window=None,
        get_swa_raw_buffer=lambda _: cache,
        get_swa_key_page_size=lambda: 16,
        wait_layer_transfer=Mock(),
    )
    batch = SimpleNamespace(forward_mode=mode)
    assert qkv.try_project_packet_qkv(attn, x[:64], None, batch, backend, pool) is None
    batch.forward_mode = ForwardMode.DECODE
    assert qkv.try_project_packet_qkv(attn, x, None, batch, backend, pool) is None
    batch.forward_mode = mode
    if mode == ForwardMode.EXTEND:
        assert (
            qkv.try_project_packet_qkv(attn, x[:4095], None, batch, backend, pool)
            is None
        )
        attn.indexer = None
        assert qkv.try_project_packet_qkv(attn, x, None, batch, backend, pool) is None
        attn.indexer = object()
    packet.assert_not_called()
    quant.assert_not_called()

    xq = None
    if mode == ForwardMode.EXTEND:
        xq = qkv.mhc.HcTokenFP8Input(
            torch.empty_like(x, dtype=torch.float8_e4m3fn), torch.ones(rows, 1), x.dtype
        )
    q, index_q = qkv.try_project_packet_qkv(attn, x, xq, batch, backend, pool)
    if xq is not None:
        quant.assert_not_called()
        assert packet.call_args.args[0][0] is xq.values
    backend.q_projection_plan.assert_called_once_with(batch, 2, 1, rows, fused_qkv=True)
    pool.wait_layer_transfer.assert_called_once_with(2)
    assert q.shape == (rows, 64, 512) and q.dtype == dtype
    assert index_q.shape == (rows, 4096) and index_q.dtype == torch.bfloat16
    args, kwargs = packet.call_args
    assert args[3] is norm and args[5] is positions
    torch.testing.assert_close(args[7], slots.int())
    assert args[8].data_ptr() == q.data_ptr()
    assert args[9].data_ptr() == cache.data_ptr()
    assert kwargs == {"skip_slot_zero": True, "index_q": index_q}
