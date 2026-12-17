import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.environ import envs
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.models import deepseek_v4_dspark as dspark
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


def _weight(width, inner):
    # Exactly representable values with a shared zero tail keep both GEMMs on
    # the same rounding boundary while exercising the actual model layouts.
    weight = torch.zeros((width, inner), device="cuda", dtype=torch.bfloat16)
    weight[:, :32] = (torch.arange(width, device="cuda") % 5 - 2)[:, None]
    return SimpleNamespace(
        weight=weight.to(torch.float8_e4m3fn).t(),
        weight_scale=torch.ones((width, 1), device="cuda", dtype=torch.float32),
    )


def _input(inner):
    x = torch.zeros((192, inner), device="cuda", dtype=torch.bfloat16)
    x[:, :32] = ((torch.arange(192, device="cuda") % 7 - 3).float() / 4)[:, None]
    return x


def _dense(x_q, linear):
    import deep_gemm

    weight = linear.weight.t()
    result = torch.empty((192, weight.shape[0]), device="cuda", dtype=torch.bfloat16)
    deep_gemm.fp8_gemm_nt(x_q, (weight, linear.weight_scale), result)
    return result


@unittest.skipUnless(is_sail(), "requires PPU")
class TestDraftFP8Projection(unittest.TestCase):
    @torch.inference_mode()
    def test_joint_projection_reuses_input_and_refreshes_captured_weights(self):
        attention = SimpleNamespace(
            wq_a=_weight(1280, 5120),
            wkv=_weight(512, 5120),
            _joint_qkva_enabled=True,
            _joint_qkva_weight=None,
        )
        attention._pack_joint_qkva_weights = lambda: (
            dspark.DSparkAttention._pack_joint_qkva_weights(attention)
        )
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_target_verify=lambda: True)
        )
        pool = SimpleNamespace(uniform_fp8=True)
        x = _input(5120)
        props = torch.cuda.get_device_properties(0)
        geometry = SimpleNamespace(
            major=props.major,
            minor=props.minor,
            name=props.name,
            total_memory=props.total_memory,
            multi_processor_count=36,
        )

        def project():
            x_q = sglang_per_token_quant_fp8(x)
            return dspark.DSparkAttention._joint_qkva(
                attention, (*x_q, x.dtype), batch, pool
            )

        with (
            mock.patch.object(fp8_utils, "is_per_token_fp8_linear", return_value=True),
            mock.patch.object(dspark, "is_unified_kv_triton", return_value=False),
            mock.patch.object(dspark, "ENABLE_JIT_DEEPGEMM", True),
            mock.patch.object(
                torch.cuda, "get_device_properties", return_value=geometry
            ),
            envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True),
        ):
            self.assertIsNotNone(project())
            addresses = [buffer.data_ptr() for buffer in attention._joint_qkva_weight]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                q, kv = project()
            for reload in (False, True):
                x.neg_()
                if reload:
                    attention.wq_a.weight_scale.mul_(2)
                    dspark.DSparkAttention._refresh_joint_qkva_weights(attention)
                    self.assertEqual(
                        [buffer.data_ptr() for buffer in attention._joint_qkva_weight],
                        addresses,
                    )
                graph.replay()
                quantized = sglang_per_token_quant_fp8(x)
                torch.testing.assert_close(
                    q, _dense(quantized, attention.wq_a), atol=0, rtol=0
                )
                torch.testing.assert_close(
                    kv, _dense(quantized, attention.wkv), atol=0, rtol=0
                )

            pool.uniform_fp8 = False
            self.assertIsNone(project())

    @torch.inference_mode()
    def test_standalone_qb_and_wob_tiles_replay(self):
        for shape, tile in (
            ((32768, 1280), (192, 256, 128, 48, 64, 3)),
            ((5120, 8192), (192, 160, 128, 48, 32, 3)),
        ):
            with (
                self.subTest(shape=shape),
                mock.patch.object(
                    fp8_utils, "is_per_token_fp8_linear", return_value=True
                ),
            ):
                linear = _weight(*shape)
                x = _input(shape[1])

                def project():
                    return dspark.DSparkAttention._run_draft_fp8_projection(
                        None, linear, x, shape, tile
                    )

                self.assertIsNotNone(project())
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = project()
                x.neg_()
                graph.replay()
                torch.testing.assert_close(
                    result,
                    _dense(sglang_per_token_quant_fp8(x), linear),
                    atol=0,
                    rtol=0,
                )
                linear.gather_output = True
                self.assertIsNone(project())


if __name__ == "__main__":
    unittest.main()
