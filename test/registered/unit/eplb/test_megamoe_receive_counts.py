import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.eplb import expert_distribution as dist
from sglang.srt.utils import Withable
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestMegaMoEReceiveCounts(unittest.TestCase):
    def setUp(self):
        self.metadata = SimpleNamespace(
            num_layers=2, num_physical_experts=6, num_local_physical_experts=2
        )
        self.gatherers = []
        self.recorders = []
        for rank in range(3):
            with patch.object(dist, "get_device", return_value="cpu"):
                gatherer = dist._SelectExpertsSinglePassGatherer(self.metadata, rank)
            recorder = object.__new__(dist._ExpertDistributionRecorderReal)
            recorder._single_pass_gatherers = {"primary": gatherer}
            recorder._accumulator = object.__new__(dist._StatAccumulator)
            recorder._current_debug_name = Withable()
            recorder._current_layer_idx = Withable()
            recorder._recording = recorder._record_current_pass = True
            recorder._disable_all = False
            self.gatherers.append(gatherer)
            self.recorders.append(recorder)
        guard = patch.object(
            dist, "megamoe_prefill_only_recorder_enabled", return_value=False
        )
        guard.start()
        self.addCleanup(guard.stop)

    def receive_counts(self, rank, num_experts=6):
        return self.recorders[rank].with_local_expert_recv_counts(
            num_experts=num_experts, ep_rank=rank, ep_size=len(self.recorders)
        )

    def test_receive_counts_match_sender_histogram_with_padding_and_empty_sender(self):
        ids = [
            torch.tensor([0, 3, 5, -1]),
            torch.tensor([3, 4, 3, -1]),
            torch.empty(0, dtype=torch.long),
        ]
        for rank, gatherer in enumerate(self.gatherers):
            gatherer.on_select_experts(1, ids[rank])
        reference = sum(g.collect()["global_physical_count"] for g in self.gatherers)
        for g in self.gatherers:
            g.reset()

        for rank, counts in enumerate(([1, 0], [0, 3], [1, 1])):
            recorder = self.recorders[rank]
            with recorder.with_current_layer(1), self.receive_counts(rank) as row:
                recorder.on_select_experts(ids[rank])
                row.add_(torch.tensor(counts, dtype=torch.int32))
            self.assertFalse(recorder._disable_all)
            local = self.gatherers[rank].collect()["global_physical_count"]
            expected = torch.zeros_like(local)
            expected[1, 2 * rank : 2 * rank + 2] = torch.tensor(counts)
            torch.testing.assert_close(local, expected)
        actual = sum(g.collect()["global_physical_count"] for g in self.gatherers)
        torch.testing.assert_close(actual, reference)

    def test_recording_and_capture_share_the_same_row(self):
        recorder = self.recorders[0]
        with recorder.with_current_layer(0):
            with self.receive_counts(0) as eager:
                address = eager.data_ptr()
            recorder._recording = False
            with patch.object(torch, "get_device_module") as device_module:
                capture = device_module.return_value.is_current_stream_capturing
                capture.return_value = False
                with self.receive_counts(0) as paused:
                    self.assertIsNone(paused)
                capture.return_value = True
                with self.receive_counts(0) as captured:
                    self.assertEqual(captured.data_ptr(), address)

    def test_incompatible_width_and_detailed_mode_preserve_sender_recording(self):
        recorder = self.recorders[1]
        with recorder.with_current_layer(1):
            with self.receive_counts(1, num_experts=9) as counts:
                self.assertIsNone(counts)
                self.assertFalse(recorder._disable_all)
            recorder._accumulator = object.__new__(dist._DetailAccumulator)
            with self.receive_counts(1) as counts:
                self.assertIsNone(counts)
                self.assertFalse(recorder._disable_all)


class TestReceiveCountsAndSharedExpert(unittest.TestCase):
    def test_fp4_receive_stats_does_not_change_shared_expert_add(self):
        from sglang.srt import runtime_context
        from sglang.srt.layers.moe import mega_moe

        def with_stats(*, cumulative_local_expert_recv_stats=None):
            raise AssertionError("CPU dispatch test must not launch the kernel")

        def without_stats():
            raise AssertionError("CPU dispatch test must not launch the kernel")

        routed = torch.tensor([[1.0, 0.25]], dtype=torch.bfloat16)
        shared = torch.tensor([[0.375, 0.5]], dtype=torch.bfloat16)
        row = torch.zeros(2, dtype=torch.int32)
        make_counts = Mock(side_effect=lambda **_: nullcontext(row))
        recorder = SimpleNamespace(with_local_expert_recv_counts=make_counts)
        group = SimpleNamespace(rank=lambda: 1, size=lambda: 2)
        parallel = SimpleNamespace(moe_ep_group=SimpleNamespace(device_group=group))
        moe = SimpleNamespace(
            experts=SimpleNamespace(num_experts=4),
            topk=SimpleNamespace(is_draft=False),
            mega_shared_l1_weights=None,
            alt_stream=None,
            num_fused_shared_experts=0,
            _forward_shared_experts=Mock(return_value=shared),
        )
        probe = mega_moe._supports_fp4_recv_stats
        self.addCleanup(probe.cache_clear)
        with (
            patch.object(mega_moe, "_device_sm", 89),
            patch.object(mega_moe, "_is_sail", True),
            patch.object(mega_moe, "_use_amd_flydsl_mega_moe", return_value=False),
            patch.object(mega_moe, "_mega_moe_mma_type", return_value="mxf4xmxf4"),
            patch.object(runtime_context, "get_parallel", return_value=parallel),
            patch.object(
                mega_moe,
                "get_global_expert_distribution_recorder",
                return_value=recorder,
            ),
            patch.object(
                mega_moe, "_run_mega_routed", side_effect=lambda *a, **k: routed.clone()
            ) as run,
        ):
            for kernel, is_draft, expects_counts in (
                (with_stats, False, True),
                (without_stats, False, False),
                (with_stats, True, False),
            ):
                with (
                    self.subTest(kernel=kernel.__name__, draft=is_draft),
                    patch.dict(
                        sys.modules,
                        {"deep_gemm": SimpleNamespace(fp4_fp4_mega_moe=kernel)},
                    ),
                ):
                    probe.cache_clear()
                    moe.topk.is_draft = is_draft
                    make_counts.reset_mock()
                    pair = mega_moe.forward_mega_moe(moe, routed, defer_mhc_add=True)
                    self.assertIsInstance(pair, mega_moe.MhcExpertPair)
                    torch.testing.assert_close(pair.routed, routed, atol=0, rtol=0)
                    self.assertIs(pair.shared, shared)
                    self.assertIs(
                        run.call_args.kwargs["eplb_load_row"],
                        row if expects_counts else None,
                    )

                    combined = mega_moe.forward_mega_moe(moe, routed)
                    torch.testing.assert_close(
                        combined, routed + shared, atol=0, rtol=0
                    )
                    self.assertIs(
                        run.call_args.kwargs["eplb_load_row"],
                        row if expects_counts else None,
                    )
                    self.assertEqual(make_counts.call_count, 2 if expects_counts else 0)
                    if expects_counts:
                        make_counts.assert_called_with(
                            num_experts=4, ep_rank=1, ep_size=2
                        )


if __name__ == "__main__":
    unittest.main()
