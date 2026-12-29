"""Check the BF16 rounding boundary of the 4K shared-expert MXFP4 path."""

import unittest

import torch

from sglang.srt.utils.device import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=20, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail() and get_device_sm() >= 89, "requires MXFP4 on PPU")
class TestSharedMxfp4Bf16Rne(CustomTestCase):
    def _check(self, x):
        from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp
        from sglang.kernels.ops.activation.silu_mul_quant import (
            silu_and_mul_post_quant_mxfp4_bf16_rne,
        )
        from sglang.srt.layers.quantization.ppu_mxfp4_utils import downcast_to_mxfp4

        product = x.new_empty((4096, 2304))
        silu_and_mul_clamp(x, product, 10.0)
        expected = downcast_to_mxfp4(product, axis=1)
        actual = silu_and_mul_post_quant_mxfp4_bf16_rne(x, 10.0)
        for name, got, ref in zip(("codes", "scales"), actual, expected, strict=True):
            with self.subTest(output=name):
                self.assertEqual(got.shape, ref.shape)
                self.assertEqual(got.dtype, ref.dtype)
                self.assertEqual(got.stride(), ref.stride())
                torch.testing.assert_close(
                    got.contiguous().view(torch.uint8),
                    ref.contiguous().view(torch.uint8),
                    rtol=0,
                    atol=0,
                )

    def test_random(self):
        rng = torch.Generator(device="cuda").manual_seed(733427905)
        self._check(
            torch.randn(
                (4096, 4608), dtype=torch.bfloat16, device="cuda", generator=rng
            )
        )

    def test_rounding_and_clamp_boundaries(self):
        # At gate=10 the BF16 products lie on E2M1 midpoints with unit scale.
        edge = torch.tensor(
            [-10.0625, -10, -9.9375, -0.0, 0.0, 9.9375, 10, 10.0625],
            dtype=torch.bfloat16,
        )
        up = edge.new_tensor([0, 0.025, 0.075, 0.125, 0.175, 0.25, 0.35, 0.5])
        x = edge.new_empty((4096, 4608))
        x[:, :2304] = edge.repeat(512)[:, None]
        x[:, 2304:] = up.repeat(288)
        x[:, -32:] = edge.repeat(4)
        self._check(x.cuda())

    def test_rejects_unsupported_inputs(self):
        from sglang.kernels.ops.activation.silu_mul_quant import (
            silu_and_mul_post_quant_mxfp4_bf16_rne,
        )

        x = torch.empty((4096, 4608), dtype=torch.bfloat16, device="cuda")
        unaligned = x.new_empty((x.numel() + 1,))[1:].view_as(x)
        for data, limit in [
            (x[:-1], 10.0),
            (x[:, :-2].contiguous(), 10.0),
            (x.t().contiguous().t(), 10.0),
            (unaligned, 10.0),
            (x.half(), 10.0),
            (x, None),
            (x, 9.5),
        ]:
            with self.subTest(shape=data.shape, dtype=data.dtype, limit=limit):
                with self.assertRaises(ValueError):
                    silu_and_mul_post_quant_mxfp4_bf16_rne(data, limit)


if __name__ == "__main__":
    unittest.main()
