import unittest

import torch

from sglang.kernels.ops.gemm.verify_greedy_top1 import ARTIFACT, GreedyHead
from sglang.kernels.ops.gemm.verify_greedy_top1_native import K, M, N
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=25, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail(), "requires PPU")
class TestGreedyVerifyHead(unittest.TestCase):
    @torch.inference_mode()
    def test_graph_replays_dense_and_top1_on_updated_inputs(self):
        if not ARTIFACT.is_file():
            self.skipTest("build verify-head-top1.hgbin for this PPU test")
        device = torch.device("cuda")
        head = GreedyHead(device)
        hidden = torch.zeros((M, K), dtype=torch.bfloat16, device=device)
        weight = torch.zeros((N, K), dtype=torch.bfloat16, device=device)
        cols = torch.arange(N, device=device)
        weight[:, 0] = (cols % 97 - 48).to(torch.bfloat16)
        weight[:, 1] = (cols % 13 - 6).to(torch.bfloat16)
        hidden[:, 0] = 1
        head.execute(hidden, weight)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits, ids = head.execute(hidden, weight)

        for sign in (1, -1):
            hidden[:, 0] = sign
            hidden[:, 1] = torch.arange(M, device=device) % 3
            hidden[0].zero_()  # Entire row ties: select the lowest token ID.
            expected = (
                hidden[:, 0:1].float() * weight[:, 0].float()
                + hidden[:, 1:2].float() * weight[:, 1].float()
            )
            head.omit.zero_()
            graph.replay()
            torch.testing.assert_close(logits, expected, atol=0, rtol=0)

            head.omit.fill_(1)
            graph.replay()
            winner = expected.argmax(dim=-1)
            torch.testing.assert_close(ids[0], winner, atol=0, rtol=0)
            torch.testing.assert_close(ids[1], winner, atol=0, rtol=0)

        head.omit.zero_()


if __name__ == "__main__":
    unittest.main()
