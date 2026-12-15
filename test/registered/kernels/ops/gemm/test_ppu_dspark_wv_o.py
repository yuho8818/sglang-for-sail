"""PPU DSpark Draft Wv/O coverage on the same FP8 checkpoint layout as Verify."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.layers.ppu_dspark_wv_o import retain_draft_wv, try_draft_wv_o
from sglang.srt.models.deepseek_v4 import _dequant_fp8_wo_a_streaming
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail(), "requires PPU")
class TestDraftWvO(CustomTestCase):
    def test_streaming_checkpoint_pair_order(self):
        w = torch.ones(8, 16).to(torch.float8_e4m3fn)
        s = torch.full((8, 1), 0.25)
        name = "mtp.0.attn.wo_a.weight"
        pair = [(name, w), ("mtp.0.attn.wo_a.scale", s)]
        for weights in (pair, pair[::-1]):
            seen = []
            bf16 = list(
                _dequant_fp8_wo_a_streaming(
                    weights, on_pair=lambda *pair: seen.append(pair)
                )
            )
            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0][0], name)
            self.assertIs(seen[0][1], w)
            self.assertIs(seen[0][2], s)
            self.assertEqual(bf16[0][0], name)
            self.assertTrue(torch.equal(bf16[0][1], (w.float() * s).bfloat16()))

    @torch.inference_mode()
    def test_bf16_to_fused_projection_replay(self):
        import deep_gemm

        api = getattr(getattr(deep_gemm, "experimental", None), "v41f_wv_o_proj", None)
        if get_platform().device_sm != 89 or not callable(api):
            self.skipTest("requires PPU1.5 and the DeepGEMM Wv/O operator")
        torch.manual_seed(4397)
        dev = "cuda"
        fp8 = torch.float8_e4m3fn
        a = torch.randn(8192, 4096, device=dev).to(fp8)
        sa = torch.full((8192, 1), 0.01, device=dev)
        b = torch.randn(5120, 8192, device=dev).to(fp8)
        sb = torch.full((5120, 1), 0.01, device=dev)
        attn = SimpleNamespace(
            attn_tp_size=1,
            wo_a=SimpleNamespace(weight=torch.empty((), device=dev)),
            wo_b=SimpleNamespace(weight=b.t(), weight_scale=sb),
            draft_wv_fp8=None,
            draft_wv_scale=None,
        )
        ctx = torch.randn(192, 8, 4096, dtype=torch.bfloat16, device=dev)
        self.assertIsNone(try_draft_wv_o(attn, ctx))
        self.assertFalse(retain_draft_wv(attn, a, sa[:, :0]))
        self.assertTrue(retain_draft_wv(attn, a, sa))
        self.assertNotEqual(a.data_ptr(), attn.draft_wv_fp8.data_ptr())
        with patch.object(deep_gemm, "experimental", None):
            self.assertIsNone(try_draft_wv_o(attn, ctx))
        attn.attn_tp_size = 2
        self.assertIsNone(try_draft_wv_o(attn, ctx))
        attn.attn_tp_size = 1

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            try_draft_wv_o(attn, ctx)
            with torch.cuda.graph(graph, stream=stream):
                result = try_draft_wv_o(attn, ctx)
        torch.cuda.current_stream().wait_stream(stream)
        ptr = attn.draft_wv_scale.data_ptr()
        for factor in (1.0, 0.5, 2.0):
            ctx.mul_(factor)
            self.assertTrue(retain_draft_wv(attn, a, sa * factor))
            self.assertEqual(attn.draft_wv_scale.data_ptr(), ptr)
            graph.replay()
            x, sx = sglang_per_token_quant_fp8(ctx.view(-1, 4096))
            ref = torch.empty_like(result)
            api(
                (x.view_as(ctx), sx.view(192, 8, 1)),
                (a.view(8, 1024, 4096), (sa * factor).view(8, 1024, 1)),
                (b, sb),
                ref,
            )
            self.assertTrue(torch.equal(result, ref))
            self.assertTrue(torch.isfinite(result).all())


if __name__ == "__main__":
    unittest.main()
