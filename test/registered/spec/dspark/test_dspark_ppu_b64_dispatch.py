import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.kernels.ops.gemm.ppu_b64_dispatch import ppu_b64_cu_count
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDsparkPpuB64Dispatch(unittest.TestCase):
    def test_only_qualified_ppu_geometries(self):
        device = torch.device("cuda", 0)
        for major, minor, cu_count, expected in (
            (8, 9, 36, 36),
            (8, 9, 39, 39),
            (8, 9, 38, None),
            (8, 0, 39, None),
        ):
            with self.subTest(capability=(major, minor), cu_count=cu_count):
                props = SimpleNamespace(
                    major=major, minor=minor, multi_processor_count=cu_count
                )
                with patch.object(
                    torch.cuda, "get_device_properties", return_value=props
                ):
                    self.assertEqual(ppu_b64_cu_count(device), expected)


if __name__ == "__main__":
    unittest.main()
