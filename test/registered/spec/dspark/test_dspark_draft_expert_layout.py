# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.eplb.expert_location_dispatch import topk_ids_logical_to_physical
from sglang.srt.speculative.dspark_components.draft_expert_layout import (
    DraftExpertLayout,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestDSparkDraftExpertLayout(unittest.TestCase):
    def test_ep64_checkpoint_destinations_cover_every_physical_slot(self):
        for replicas in (0, 64, 256):
            with self.subTest(replicas=replicas):
                layout = DraftExpertLayout(128, replicas, 64)
                physical_to_logical = {}
                for expert_id in range(128):
                    for physical_id in layout.physical_ids(expert_id):
                        self.assertNotIn(physical_id, physical_to_logical)
                        physical_to_logical[physical_id] = expert_id
                self.assertEqual(
                    physical_to_logical,
                    {i: i % 128 for i in range(128 + replicas)},
                )
        self.assertEqual(
            tuple(DraftExpertLayout(128, 64, 64).physical_ids(0)), (0, 128)
        )
        self.assertEqual(tuple(DraftExpertLayout(128, 64, 64).physical_ids(64)), (64,))

    def test_nondivisible_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "divide evenly"):
            DraftExpertLayout(128, 32, 64)
        with self.assertRaisesRegex(ValueError, "divide evenly"):
            DraftExpertLayout(128, -64, 64)

    def test_dispatch_maps_match_weight_loading(self):
        for replica_count in (0, 64):
            layout = DraftExpertLayout(128, replica_count, 64)
            dispatch = layout.make_dispatch_info("cpu")
            self.assertEqual(dispatch.num_physical_experts, 128 + replica_count)
            self.assertEqual(dispatch.ep_dispatch_algorithm, "dynamic")
            mapping, counts = dispatch.mega_gate_maps
            for logical_id, (row, count) in enumerate(
                zip(mapping.tolist(), counts.tolist())
            ):
                self.assertEqual(
                    tuple(row[:count]), tuple(layout.physical_ids(logical_id))
                )
                self.assertTrue(all(i == -1 for i in row[count:]))

    def test_routing_can_use_replicas_without_changing_logical_experts(self):
        dispatch = DraftExpertLayout(128, 64, 64).make_dispatch_info("cpu")
        logical_ids = torch.tensor([[0, 63, 64]], dtype=torch.int32).expand(1024, -1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            physical_ids = topk_ids_logical_to_physical(logical_ids, dispatch)
        torch.testing.assert_close(physical_ids.remainder(128), logical_ids)
        self.assertEqual(set(physical_ids[:, 0].tolist()), {0, 128})
        self.assertEqual(set(physical_ids[:, 1].tolist()), {63, 191})
        self.assertEqual(set(physical_ids[:, 2].tolist()), {64})

    def test_post_load_resets_w2_and_shares_replica_dispatch(self):
        from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark

        calls = Mock()
        dispatch = object()
        calls.make_dispatch_info.return_value = dispatch
        device = torch.device("cpu")

        def make_stage():
            return SimpleNamespace(
                mlp=SimpleNamespace(
                    gate=SimpleNamespace(weight=SimpleNamespace(device=device)),
                    topk=SimpleNamespace(),
                ),
                self_attn=SimpleNamespace(draft_mega_rope=None),
                refresh_mhc_norm_weight_cache=calls.refresh_mhc,
            )

        draft = SimpleNamespace(
            markov_head=SimpleNamespace(
                _draft_w2_cache=SimpleNamespace(reset=calls.reset_w2)
            ),
            draft_expert_layout=SimpleNamespace(
                make_dispatch_info=calls.make_dispatch_info
            ),
            stages=[make_stage(), make_stage()],
        )
        DeepseekV4ForCausalLMDSpark.post_load_weights(draft)

        self.assertEqual(
            [call[0] for call in calls.mock_calls],
            ["reset_w2", "make_dispatch_info", "refresh_mhc", "refresh_mhc"],
        )
        calls.make_dispatch_info.assert_called_once_with(device)
        for stage in draft.stages:
            self.assertIs(stage.mlp.topk.draft_expert_dispatch_info, dispatch)


if __name__ == "__main__":
    unittest.main()
