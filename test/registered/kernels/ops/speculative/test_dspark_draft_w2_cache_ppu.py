import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.kernels.ops.speculative.dspark import draft_markov_w2_cache as w2
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_utils import capture_mode
from sglang.srt.models.deepseek_v4_dspark import (
    DeepseekV4ForCausalLMDSpark,
    DSparkV4MarkovHead,
    MarkovW2ShardGeometry,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.dspark_components.dspark_draft import DraftNoise
from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
    DsparkDraftSampler,
)
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=25, suite="extra-test-1-gpu-ppu")

DEVICE = torch.device("cuda")
ARTIFACT = Path(w2.__file__).with_name("markov-cache-w2.hgbin")


def _quantized_weights():
    # Dyadic values keep round-to-BF16 exact across accumulation orders.
    torch.manual_seed(82)
    return (
        torch.randint(-4, 5, (w2.VOCAB, w2.HIDDEN), device=DEVICE)
        .to(torch.bfloat16)
        .mul_(1 / 32)
    )


@unittest.skipUnless(is_sail(), "requires PPU")
class TestDraftW2Cache(CustomTestCase):
    def setUp(self):
        super().setUp()
        if not ARTIFACT.is_file():
            self.skipTest("build the optional markov-cache-w2.hgbin for this PPU test")

    @torch.inference_mode()
    def test_native_cache_replay_eviction_and_invalid_ids(self):
        weight = _quantized_weights()
        tokens = torch.arange(w2.ROWS, device=DEVICE, dtype=torch.int64)

        # Use an actual gather to cover the lookup in addition to the cache table.
        def embed(ids):
            return F.embedding(ids, weight)

        cache = w2.MarkovW2Cache(DEVICE, w2.W2Kernel())
        cache.project(tokens, embed, weight)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output, miss = cache.project(tokens, embed, weight)
        cache.reset()

        def check(expected_miss):
            graph.replay()
            valid = (tokens >= 0) & (tokens < w2.VOCAB)
            safe = torch.where(valid, tokens, 0)
            expected = F.linear(embed(safe), weight)
            expected[~valid] = 0
            self.assertEqual(miss.item(), expected_miss)
            torch.testing.assert_close(output, expected, atol=0, rtol=0)

        check(w2.ROWS)
        check(0)
        bogus = torch.tensor([-1, w2.VOCAB, (1 << 32) + 3], device=DEVICE)
        tokens[:3].copy_(bogus)
        mapping, keys, cursor = (
            cache.mapping.clone(),
            cache.keys.clone(),
            cache.cursor.clone(),
        )
        check(3)
        for after, before in (
            (cache.mapping, mapping),
            (cache.keys, keys),
            (cache.cursor, cursor),
        ):
            torch.testing.assert_close(after, before, atol=0, rtol=0)
        tokens[:3].copy_(torch.tensor([0, w2.VOCAB - 2, w2.VOCAB - 3], device=DEVICE))
        check(2)
        check(0)
        # Wrap the ring, then take the original tokens whose reverse map is stale.
        ordinals = torch.arange(w2.ROWS, device=DEVICE, dtype=torch.int64)
        for start in (w2.ROWS, 2 * w2.ROWS, 0):
            tokens.copy_(ordinals + start)
            check(w2.ROWS)
            check(0)
        tokens.fill_(w2.VOCAB - 1)
        check(w2.ROWS)
        check(0)
        self.assertEqual(int((cache.keys == w2.VOCAB - 1).sum()), 1)

    @torch.inference_mode()
    def test_b64_sampler_cache_only_later_steps_and_reload(self):
        with (
            envs.SGLANG_DSPARK_OPT_MARKOV_W2_BF16.override(True),
            envs.SGLANG_OPT_PPU_DSPARK_BF16_MARKOV_W2.override(False),
        ):
            head = DSparkV4MarkovHead(
                vocab_size=w2.VOCAB, markov_rank=w2.HIDDEN, is_dsv41=True
            ).to(DEVICE)
        head.markov_w1 = torch.nn.Embedding(
            w2.VOCAB, w2.HIDDEN, device=DEVICE, dtype=torch.bfloat16
        )
        head.markov_w1.weight.copy_(_quantized_weights())
        head.markov_w2.weight.copy_(_quantized_weights())
        head._tp_shard = MarkovW2ShardGeometry(
            tp_size=1,
            org_vocab_start=0,
            org_vocab_end=w2.VOCAB,
            num_embeddings_per_partition=w2.VOCAB,
            num_embeddings_padded=w2.VOCAB,
        )
        gamma = 3
        base = torch.zeros(
            w2.ROWS * gamma, w2.VOCAB, device=DEVICE, dtype=torch.bfloat16
        )
        hidden = torch.zeros(w2.ROWS * gamma, 1, device=DEVICE)
        ids = torch.arange(w2.ROWS * gamma, device=DEVICE, dtype=torch.int64)
        model = SimpleNamespace(
            markov_head=head,
            confidence_head=None,
            sample_from_anchor=True,
            lm_head=SimpleNamespace(org_vocab_size=w2.VOCAB),
            compute_base_logits=lambda hidden: (base, None),
            draft_expert_layout=None,
            stages=(),
        )

        def build(force_topk=0):
            return DsparkDraftSampler(
                model=model,
                gamma=gamma,
                max_bs=w2.ROWS,
                device=DEVICE,
                noise=DraftNoise(
                    key=37, offset=torch.zeros(1, device=DEVICE, dtype=torch.int64)
                ),
                tp_sync=SimpleNamespace(sync=lambda site, value: value),
                greedy_draft=False,
                force_topk=force_topk,
            )

        with (
            envs.SGLANG_EXPERIMENT_PPU_DSV41_DRAFT_MARKOV_W2_CACHE.override(True),
            envs.SGLANG_EXPERIMENT_PPU_DSV41_DRAFT_ANCHOR_W2_OVERLAP.override(False),
        ):
            sampler = build()
            self.assertFalse(build(force_topk=1024)._w2_row_cache_enabled)
        with (
            envs.SGLANG_EXPERIMENT_PPU_DSV41_DRAFT_MARKOV_W2_CACHE.override(False),
            envs.SGLANG_EXPERIMENT_PPU_DSV41_DRAFT_ANCHOR_W2_OVERLAP.override(False),
        ):
            reference = build()
        base[:, 4] = 32  # Deterministic picks exercise populated and reused bias rows.
        # On a 39-CU test host, run the original 36-CTA binary for this regression
        # without changing the sampler's production 36-CU eligibility check.
        props_path = "sglang.kernels.ops.gemm.ppu_b64_dispatch.ppu_b64_cu_count"
        with (
            get_parallel().override(attn_tp_size=1),
            mock.patch(props_path, return_value=36),
            mock.patch.object(capture_mode, "is_capture_mode", True),
        ):
            sampler(hidden, ids)
            cache = sampler._w2_row_cache
            self.assertIsNotNone(cache)
            graph = torch.cuda.CUDAGraph()
            with (
                mock.patch.object(
                    head, "step_bias", wraps=head.step_bias
                ) as uncached_w2,
                mock.patch.object(cache, "project", wraps=cache.project) as cached_w2,
                torch.cuda.graph(graph),
            ):
                sampler(hidden, ids)
            self.assertEqual(uncached_w2.call_count, 1)
            self.assertEqual(cached_w2.call_count, 2)

        cache.reset()
        sampler._noise.offset.zero_()
        for token, reload in ((4, False), (4, False), (7, False), (7, True)):
            base.zero_()
            base[:, token] = 32
            if reload:
                head.markov_w2.weight.neg_()
                self.assertTrue(torch.any(cache.keys >= 0))
                DeepseekV4ForCausalLMDSpark.post_load_weights(model)
                self.assertTrue(torch.all(cache.keys == -1))
            reference(hidden, ids)
            graph.replay()
            torch.testing.assert_close(sampler.out, reference.out, atol=0, rtol=0)
            torch.testing.assert_close(
                sampler.step_logits, reference.step_logits, atol=0, rtol=0
            )
            self.assertEqual(
                sampler._noise.offset.item(), reference._noise.offset.item()
            )


if __name__ == "__main__":
    unittest.main()
