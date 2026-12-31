"""DSV4.1 packed projection correctness and CUDA graph lifetime on M890P."""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.jit.utils.common import is_sail_runtime


def pair(*shape):
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    scale = torch.rand((*shape[:-1], 1), device="cuda") * 0.025
    return (x * 16).to(torch.float8_e4m3fn), scale


@unittest.skipUnless(is_sail_runtime(), "requires PPU")
class TestPackedProjection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import deep_gemm
        from sglang.srt.layers import ppu_dsv41_packed

        props = torch.cuda.get_device_properties(0)
        if props.name != "ZW-M890P" or props.multi_processor_count != 39:
            raise unittest.SkipTest("requires 39-CU M890P")
        if not hasattr(deep_gemm, "fp8_b64_projection"):
            raise unittest.SkipTest("requires DeepGEMM packed projection support")
        cls.dg = deep_gemm
        cls.ops = ppu_dsv41_packed

    @torch.inference_mode()
    def check_output(self, rows):
        with torch.cuda.stream(torch.cuda.Stream()):
            x, sx = pair(rows, 8, 4096)
            w, sw = pair(5120, 8192)
            attn = SimpleNamespace(
                attn_tp_size=1,
                mega_wo_a=pair(8, 1024, 4096),
                wo_b=SimpleNamespace(weight=w, weight_scale=sw),
            )
            self.ops.prepare_output(attn)
            self.assertIsNone(self.ops.output_projection(attn, x[:17], sx[:17]))
            self.ops.output_projection(attn, x, sx)
            ref = torch.empty(rows, 5120, device="cuda", dtype=torch.bfloat16)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                y = self.ops.output_projection(attn, x, sx)
            for reload in (False, True):
                if reload:
                    sx[::13].zero_()
                    attn.wo_b.weight = w.t()
                    w.copy_(pair(5120, 8192)[0])
                    attn.mega_wo_a[1].mul_(0.9)
                    self.ops.prepare_output(attn)
                graph.replay()
                self.dg.experimental.v41f_wv_o_proj(
                    (x, sx), attn.mega_wo_a, (w, sw), ref
                )
                self.assertTrue(torch.equal(y.view(torch.uint8), ref.view(torch.uint8)))

    def test_output(self):
        rows = [256]
        if hasattr(self.dg, "fp8_decode_projection"):
            rows.extend((32, 64, 96))
        for m in rows:
            with self.subTest(m=m):
                self.check_output(m)

    @torch.inference_mode()
    def test_shared(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            mlp = SimpleNamespace()
            layouts = (("gate_up_proj", 4608, 5120), ("down_proj", 5120, 2304))
            for name, n, k in layouts:
                w, sw = pair(n, k)
                setattr(mlp, name, SimpleNamespace(weight=w.t(), weight_scale=sw))
            self.ops.prepare_shared(mlp)
            for name, n, k in layouts:
                layer = getattr(mlp, name)
                x, sx = pair(256, k)
                y = torch.empty(256, n, device="cuda", dtype=torch.bfloat16)
                ref = torch.empty_like(y)
                multi = hasattr(self.dg, "fp8_decode_projection")
                for m in (17, 24, 32, 48, 64, 96, 128, 192, 224, 384, 512, 768, 1024):
                    with self.subTest(layer=name, m=m):
                        inputs = pair(m, k)
                        dst = y.new_full((m, n), 7)
                        hit = self.ops.project(*inputs, layer._ppu_b64, dst)
                        expected = m in (32, 64, 96, 128) or (
                            m == 192 if k == 5120 else m in (512, 768, 1024)
                        )
                        self.assertEqual(hit, multi and expected)
                        if hit:
                            target = torch.empty_like(dst)
                            self.dg.fp8_gemm_nt(
                                inputs, (layer.weight.t(), layer.weight_scale), target
                            )
                            self.assertTrue(torch.equal(dst, target))
                        else:
                            self.assertTrue((dst == 7).all().item())
                self.assertFalse(self.ops.project(x, sx[:1], layer._ppu_b64, y))
                self.assertTrue(self.ops.project(x, sx, layer._ppu_b64, y))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self.ops.project(x, sx, layer._ppu_b64, y)
                for reload in (False, True):
                    if reload:
                        layer.weight.t().copy_(pair(n, k)[0])
                        layer.weight_scale.mul_(0.5)
                        sx[::7].zero_()
                        self.ops.prepare_shared(mlp)
                    graph.replay()
                    self.dg.fp8_gemm_nt(
                        (x, sx), (layer.weight.t(), layer.weight_scale), ref
                    )
                    self.assertTrue(
                        torch.equal(y.view(torch.uint8), ref.view(torch.uint8))
                    )

    @torch.inference_mode()
    def test_draft_shared(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            mlp = SimpleNamespace()
            layouts = (("gate_up_proj", 4608, 5120), ("down_proj", 5120, 2304))
            for name, n, k in layouts:
                w, sw = pair(n, k)
                setattr(mlp, name, SimpleNamespace(weight=w.t(), weight_scale=sw))
            self.ops.prepare_shared(mlp, draft=True)
            for name, n, k in layouts:
                layer = getattr(mlp, name)
                for m in (23, 24, 25, 32, 47, 48, 49, 96, 192, 384, 768):
                    with self.subTest(layer=name, m=m):
                        x, sx = pair(m, k)
                        # Guard the rows after the logical output, including the
                        # unused half of the last MMA tile for 24-row inputs.
                        storage = torch.full(
                            (m + 8, n), 7, device="cuda", dtype=torch.bfloat16
                        )
                        dst = storage[:m]
                        hit = self.ops.project(x, sx, layer._ppu_b64, dst)
                        expected = m in (24, 96) or (
                            m in (48, 192) if k == 5120 else m == 768
                        )
                        self.assertEqual(hit, expected)
                        if not hit:
                            self.assertTrue((storage == 7).all().item())
                            continue
                        ref = torch.empty_like(dst)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            self.ops.project(x, sx, layer._ppu_b64, dst)
                        for reload in (False, True):
                            if reload:
                                sx[::3].zero_()
                                layer.weight_scale.mul_(0.875)
                                self.ops.prepare_shared(mlp, draft=True)
                            dst.fill_(float("nan"))
                            graph.replay()
                            self.dg.fp8_gemm_nt(
                                (x, sx), (layer.weight.t(), layer.weight_scale), ref
                            )
                            self.assertTrue(torch.equal(dst, ref))
                            self.assertTrue((storage[m:] == 7).all().item())


if __name__ == "__main__":
    unittest.main()
