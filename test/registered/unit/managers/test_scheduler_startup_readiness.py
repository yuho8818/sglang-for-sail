"""Engine and Scheduler-local benchmark readiness are separate handshakes."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import scheduler as sched  # noqa: E402
from sglang.srt.managers.scheduler_components import decode_benchmark  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.mark.parametrize("use_rust, use_bench", [(True, True), (False, False)])
@pytest.mark.parametrize("warmup_fails", [False, True])
def test_startup_readiness_order(monkeypatch, use_rust, use_bench, warmup_fails):
    events = []
    scheduler = object.__new__(sched.Scheduler)
    rust_server = Mock() if use_rust else None
    scheduler.rust_server = rust_server
    scheduler.max_total_num_tokens = 20_000
    scheduler.max_req_input_len = 8192
    scheduler.startup_time = 0.0
    scheduler._hicache_l3_layout = lambda: None
    scheduler.get_cold_prefill_input_limit = lambda: 3584
    scheduler.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(build_eplb_async_host_mirror=Mock())
    )
    scheduler.metrics_reporter = SimpleNamespace(
        start_scheduler_time_accounting=Mock(), _shutdown_fpm=Mock()
    )
    scheduler.output_streamer = SimpleNamespace()
    scheduler.async_d2h_worker = None
    scheduler.gracefully_exit = False
    scheduler.dump_requests_before_crash = Mock()
    scheduler.device_module = SimpleNamespace(StreamContext=lambda _: nullcontext())
    scheduler.schedule_stream = object()

    if rust_server is not None:
        rust_server.set_cold_prefill_input_limit.side_effect = lambda _: events.append(
            "cold-limit"
        )

    def prewarm():
        events.append("warmup")
        if warmup_fails:
            raise RuntimeError("warmup failed")

    scheduler._prepare_torch_event_loop = prewarm
    pipe = Mock()
    pipe.send.side_effect = lambda _: events.append("engine-ready")
    benchmark = Mock()

    def benchmark_emit(event):
        assert event == "ready"
        assert scheduler.decode_benchmark is benchmark
        assert scheduler.metrics_reporter.decode_benchmark is benchmark
        assert scheduler.output_streamer.decode_benchmark is benchmark
        events.append("benchmark-ready")

    benchmark.emit.side_effect = benchmark_emit
    make_benchmark = Mock(return_value=benchmark)
    monkeypatch.setattr(decode_benchmark, "SchedulerDecodeBenchmark", make_benchmark)
    monkeypatch.setattr(sched, "Scheduler", Mock(return_value=scheduler))
    monkeypatch.setattr(sched, "load_plugins", Mock())
    monkeypatch.setattr(sched, "publish", Mock())
    monkeypatch.setattr(sched, "resolve_spawn_dp_rank", lambda rank: rank)
    monkeypatch.setattr(sched, "spawn_world_rank", Mock(return_value=0))
    monkeypatch.setattr(sched, "configure_scheduler_process", Mock())
    monkeypatch.setattr(sched.psutil, "Process", Mock())
    monkeypatch.setattr(sched, "use_mlx", lambda: False)
    monkeypatch.setattr(sched, "triton_load_watch", Mock())
    monkeypatch.setattr(sched, "get_parallel", lambda: SimpleNamespace(attn_dp_rank=0))
    monkeypatch.setattr(
        sched,
        "get_serving",
        lambda: SimpleNamespace(warmups="prefill_shapes", grpc_port=None),
    )
    monkeypatch.setattr(
        sched, "get_observability", lambda: SimpleNamespace(enable_trace=False)
    )
    monkeypatch.setattr(
        sched, "dispatch_event_loop", lambda _: events.append("event-loop")
    )
    monkeypatch.setenv("SGLANG_KILLPG_ON_SCHEDULER_EXCEPTION", "0")

    config = object() if use_bench else None

    def launch():
        sched.run_scheduler_process(
            object(), object(), 0, 0, 0, 0, pipe, decode_benchmark_config=config
        )

    expected = (["cold-limit"] if use_rust else []) + ["warmup"]
    if warmup_fails:
        with pytest.raises(SystemExit) as exc:
            launch()
        assert exc.value.code == 1
        pipe.send.assert_not_called()
        make_benchmark.assert_not_called()
    else:
        launch()
        pipe.send.assert_called_once()
        info = pipe.send.call_args.args[0]
        assert info["status"] == "ready"
        if use_rust:
            rust_server.set_cold_prefill_input_limit.assert_called_once_with(3584)
            assert "rust_server_pid" in info
        else:
            assert info["cold_prefill_input_limit"] == 3584
        expected += ["engine-ready"] + (["benchmark-ready"] if use_bench else [])
        expected += ["event-loop"]
    assert events == expected
