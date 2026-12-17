"""Check the grouped DeepSeek V4 Q-only RoPE against the Q+K launch."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4 import norm_rope
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(torch.cuda.is_available(), "requires a device")
class TestQOnlyRoPE(unittest.TestCase):
    def test_strided_q_and_dispatch_boundaries(self):
        with envs.SGLANG_OPT_DSV4_Q_ONLY_ROPE_FREQ_REUSE.override(False):
            baseline = norm_rope._jit_fused_rope_module.__wrapped__()
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                with envs.SGLANG_OPT_DSV4_Q_ONLY_ROPE_FREQ_REUSE.override(enabled):
                    module = norm_rope._jit_fused_rope_module.__wrapped__()
                self._check_strided_q_and_dispatch_boundaries(baseline, module)

    def _check_strided_q_and_dispatch_boundaries(self, baseline, module):
        torch.manual_seed(1733)
        phase = torch.randn((521, 32), device="cuda")
        freqs = torch.polar(torch.ones_like(phase), phase)
        scenarios = [
            (255, 64),
            (256, 64),
            (257, 128),
            (256, 8),
            (256, 16),
            (256, 32),
            (256, 24),  # Unsupported head count: fall back to the ordinary kernel.
        ]
        for rows, heads in scenarios:
            for dtype in (torch.int32, torch.int64):
                for inverse in (False, True):
                    with self.subTest(
                        rows=rows, heads=heads, dtype=dtype, inverse=inverse
                    ):
                        q = torch.randn(
                            (rows, heads, 512), dtype=torch.bfloat16, device="cuda"
                        )
                        qk = q.clone()
                        expected_q = q.clone()
                        k = torch.randn_like(q[:, :1, -64:]).contiguous()
                        expected_k = k.clone()
                        pos = torch.arange(521 - rows, 521, dtype=dtype, device="cuda")
                        with patch.object(
                            norm_rope, "_jit_fused_rope_module", return_value=baseline
                        ):
                            norm_rope.fused_rope_inplace(
                                expected_q[..., -64:], expected_k, freqs, pos, inverse
                            )
                        with patch.object(
                            norm_rope, "_jit_fused_rope_module", return_value=module
                        ):
                            norm_rope.fused_rope_inplace(
                                q[..., -64:], None, freqs, pos, inverse
                            )
                            norm_rope.fused_rope_inplace(
                                qk[..., -64:], k, freqs, pos, inverse
                            )
                        self.assertTrue(
                            torch.equal(
                                q.view(torch.int16), expected_q.view(torch.int16)
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                qk.view(torch.int16), expected_q.view(torch.int16)
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                k.view(torch.int16), expected_k.view(torch.int16)
                            )
                        )


if __name__ == "__main__":
    unittest.main()
