"""CPU-only SAIL MegaMoE scheduling and verification dispatch checks."""

import ast
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "batch,rows,expected",
    [(8, 32, 0), (16, 64, 16), (32, 128, 32), (64, 256, 0), (16, 48, 0), (32, 64, 0)],
)
def test_fp4_verify_tier(batch, rows, expected):
    path = Path(__file__).resolve().parents[5] / "python/sglang/srt/layers/moe/mega_moe.py"
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_fp4_verify_batch_size"
    ]
    ns = {"_is_sail": True, "get_is_capture_mode": lambda: True}
    exec(compile(tree, str(path), "exec"), ns)  # noqa: S102
    select = ns["_fp4_verify_batch_size"]
    inputs = Mock(batch_size=batch)
    inputs.forward_mode.is_target_verify.return_value = True
    assert select(inputs, rows) == expected
    assert select(None, rows) == 0
    inputs.forward_mode.is_target_verify.return_value = False
    assert select(inputs, rows) == 0
    inputs.forward_mode.is_target_verify.return_value = True
    ns["get_is_capture_mode"] = lambda: False
    assert select(inputs, rows) == 0
    ns.update(_is_sail=False, get_is_capture_mode=lambda: True)
    assert select(inputs, rows) == 0


@pytest.fixture(scope="module")
def host_code():
    # Load just the host policy without importing the accelerator backends.
    root = Path(__file__).resolve().parents[5]
    path = root / "python/sglang/srt/layers/moe/mega_moe.py"
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("_shared_schedule", "_run_staged_prefill")
    ]
    return compile(tree, str(path), "exec")


@pytest.fixture
def host(host_code):
    envs = Mock()
    envs.SGLANG_OPT_PPU_MXFP4_PREFILL_SHARED.get.return_value = False
    envs.SGLANG_OPT_PPU_MXFP4_PREFILL.get.return_value = True
    envs.SGLANG_OPT_PPU_MXFP4_PREFILL_SKIP_BF16.get.return_value = False
    parallel = Mock(attn_dp_size=8, attn_cp_size=1, attn_tp_size=1)
    parallel.moe_ep_group.device_group.size.return_value = 8
    cuda = Mock()
    cuda.is_current_stream_capturing.return_value = False
    cuda.get_device_properties.return_value.multi_processor_count = 39
    runtime = Mock()
    runtime.features.enable_decoder_swa_bounded_replay = True
    namespace = {
        "envs": envs,
        "_prefill_shared_stream": Mock(),
        "_is_sail": True,
        "_device_sm": 89,
        "get_exec": lambda: runtime,
        "get_parallel": lambda: parallel,
        "get_is_capture_mode": lambda: False,
        "is_dsa_enable_prefill_cp": lambda: False,
        "_mega_moe_mma_type": lambda experts: "mxf4xmxf4",
        "_mega_moe_max_num_sms": lambda: None,
        "torch": SimpleNamespace(cuda=cuda),
    }
    exec(host_code, namespace)  # noqa: S102
    return SimpleNamespace(**namespace)


@pytest.fixture
def schedule(host):
    return host._shared_schedule


@pytest.mark.parametrize(
    "counts,front,tail",
    [
        ([0], None, None),
        ([140], "tail", "tail"),
        ([280], "tail", "tail"),
        ([560], "tail", "tail"),
        ([561], "front", "tail"),
        ([1024], "front", "tail"),
        ([2048], "front", "tail"),
        ([4096], "front", None),
        ([4097], None, None),
        ([8192], None, None),
        ([560, 561], "front", "tail"),
        ([2048, 4096], "front", None),
        ([2048, 8192], None, None),
        ([560, 0], None, None),
        ([-1, 561], None, None),
    ],
)
def test_shared_schedule(schedule, monkeypatch, counts, front, tail):
    deep_gemm = Mock()
    deep_gemm.get_num_sms.return_value = 39
    monkeypatch.setitem(sys.modules, "deep_gemm", deep_gemm)
    moe = SimpleNamespace(
        config=SimpleNamespace(
            model_type="deepseek_v41",
            hidden_size=5120,
            kv_source_layer_ids=[1, 3],
            num_hidden_layers=5,
        ),
        experts=object(),
        num_fused_shared_experts=0,
        mega_shared_l1_weights=None,
    )
    batch = Mock(global_num_tokens_cpu=counts * (8 // len(counts)))
    batch.forward_mode.is_extend_or_draft_extend_or_mixed.return_value = True
    moe.layer_id = 3
    assert schedule(moe, batch) == tail
    moe.layer_id = 2
    assert schedule(moe, batch) == front

    fallback = None if front == "front" else front
    deep_gemm.get_num_sms.return_value = 36
    assert schedule(moe, batch) == fallback
    deep_gemm.get_num_sms.return_value = 39
    deep_gemm.set_mega_moe_phase_config = None
    assert schedule(moe, batch) == fallback


@pytest.fixture
def full_4k(host, monkeypatch):
    host.envs.SGLANG_OPT_PPU_MXFP4_PREFILL_SHARED.get.return_value = True
    deep_gemm = Mock()
    deep_gemm.get_num_sms.return_value = 39
    monkeypatch.setitem(sys.modules, "deep_gemm", deep_gemm)
    moe = SimpleNamespace(
        config=SimpleNamespace(
            model_type="deepseek_v41",
            hidden_size=5120,
            kv_source_layer_ids=[1, 20],
            num_hidden_layers=40,
        ),
        layer_id=19,
        experts=object(),
        num_fused_shared_experts=0,
        mega_shared_l1_weights=None,
    )
    batch = Mock(
        global_num_tokens_cpu=[4096] * 8,
        is_uniform_4k_extend=True,
        tbo_split_seq_index=None,
    )
    batch.forward_mode.is_extend_or_draft_extend_or_mixed.return_value = True
    return moe, batch


def test_reduce_layer_boundary(schedule, full_4k):
    moe, batch = full_4k
    for layer in range(40):
        moe.layer_id = layer
        assert schedule(moe, batch) == ("reduce" if layer < 20 else None)
    moe.layer_id = 20
    batch.global_num_tokens_cpu = [2048] * 8
    assert schedule(moe, batch) == "tail"


def test_reduce_never_extends_beyond_first_20_layers(schedule, full_4k):
    moe, batch = full_4k
    moe.config.kv_source_layer_ids = [1, 24]
    moe.layer_id = 20
    assert schedule(moe, batch) == "front"


def test_legacy_batch_without_vote(schedule, full_4k):
    moe, batch = full_4k
    del batch.is_uniform_4k_extend
    assert schedule(moe, batch) == "front"


@pytest.mark.parametrize(
    "flag,value",
    [
        ("SGLANG_OPT_PPU_MXFP4_PREFILL_SHARED", False),
        ("SGLANG_OPT_PPU_MXFP4_PREFILL", False),
        ("SGLANG_OPT_PPU_MXFP4_PREFILL_SKIP_BF16", True),
    ],
)
def test_reduce_feature_flags(host, full_4k, flag, value):
    getattr(host.envs, flag).get.return_value = value
    assert host._shared_schedule(*full_4k) == "front"


@pytest.mark.parametrize(
    "vote,split", [(False, None), (None, None), (1, None), (True, 0), (True, 2)]
)
def test_reduce_requires_global_vote_and_no_tbo(schedule, full_4k, vote, split):
    moe, batch = full_4k
    batch.is_uniform_4k_extend = vote
    batch.tbo_split_seq_index = split
    assert schedule(moe, batch) == "front"


@pytest.mark.parametrize(
    "count,expected",
    [(0, None), (560, "front"), (2048, "front"), (4095, "front"), (4097, None)],
)
def test_reduce_rechecks_each_rank(schedule, full_4k, count, expected):
    moe, batch = full_4k
    for rank in range(8):
        batch.global_num_tokens_cpu = [4096] * 8
        batch.global_num_tokens_cpu[rank] = count
        assert schedule(moe, batch) == expected


def test_reduce_backend_guards(host, full_4k):
    cuda = host.torch.cuda
    cuda.is_current_stream_capturing.return_value = True
    assert host._shared_schedule(*full_4k) is None
    cuda.is_current_stream_capturing.return_value = False
    deep_gemm = sys.modules["deep_gemm"]
    deep_gemm.get_num_sms.return_value = 36
    assert host._shared_schedule(*full_4k) is None
    deep_gemm.get_num_sms.return_value = 39
    deep_gemm.set_mega_moe_phase_config = None
    assert host._shared_schedule(*full_4k) is None


@pytest.mark.parametrize(
    "reduce_only", [None, False, True], ids=["legacy", "front", "reduce"]
)
@pytest.mark.parametrize("failure", [None, "l1", "l2", "shared", "reduce"])
def test_staged_prefill_order_and_cleanup(host, reduce_only, failure):
    events = []
    main, side = Mock(), Mock()
    hidden = Mock(device="cuda")
    host.torch.cuda.current_stream.return_value = main
    host._prefill_shared_stream.return_value = side

    def wait_main(stream):
        assert stream is main
        events.append("wait-main")

    def wait_side(stream):
        assert stream is side
        events.append("wait-side")

    @contextmanager
    def use_side(stream):
        assert stream is side
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    def record(stream):
        assert stream is side
        events.append("record")

    side.wait_stream.side_effect = wait_main
    main.wait_stream.side_effect = wait_side
    host.torch.cuda.stream.side_effect = use_side
    hidden.record_stream.side_effect = record

    def phase(mask, sms):
        events.append((mask, sms))

    def invoke(name):
        events.append(name)
        if failure == name:
            raise RuntimeError(name)

    def launch():
        invoke({7: "l1", 8: "l2", 4: "reduce"}[events[-1][0]])

    def shared():
        invoke("shared")

    # The legacy callback may have no reduce_only attribute.
    if reduce_only is not None:
        shared.reduce_only = reduce_only
    side_work = ["wait-main", "enter", "record", "shared", "exit"]
    l2 = [(8, 39 if reduce_only else 29), "l2"]
    expected = [(7, 0), "l1"]
    expected.extend(l2 + side_work if reduce_only else side_work + l2)
    expected.extend([(4, 0), "reduce"])
    if failure:
        expected = expected[: expected.index(failure) + 1]
        if failure == "shared":
            expected.append("exit")
        with pytest.raises(RuntimeError, match=failure):
            host._run_staged_prefill(phase, launch, shared, hidden)
    else:
        host._run_staged_prefill(phase, launch, shared, hidden)
    assert events == expected + [(0, 0), "wait-side"]
