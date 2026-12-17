"""CPU checks that the optional greedy Verify head cannot replace Force Top-K."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")

COMPONENTS = (
    Path(__file__).resolve().parents[4]
    / "python/sglang/srt/speculative/dspark_components"
)


class TestGreedyTop1Dispatch(unittest.TestCase):
    def test_force_topk_and_logprobs_do_not_arm_the_greedy_head(self):
        path = COMPONENTS / "dspark_worker_v2.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        predicate = next(
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "allow_greedy_top1"
                for t in n.targets
            )
        )
        worker = SimpleNamespace(
            _force_topk=0,
            _draft_force_topk=0,
            verify_num_draft_tokens=4,
            _verify_planner=SimpleNamespace(mode_value="static"),
            _verify_epilogue=None,
            _observers=SimpleNamespace(
                _sts_collect_path=None, _block_accept_recorder=None
            ),
        )
        batch = SimpleNamespace(return_logprob=False, has_grammar=False)
        sampling = SimpleNamespace(
            is_all_greedy=True,
            has_watermark_candidates=False,
            sampling_mask_batch_indices=None,
        )
        flag = Mock(return_value=True)
        namespace = dict(
            is_sail=lambda: True,
            envs=SimpleNamespace(
                SGLANG_EXPERIMENT_PPU_DSV41_VERIFY_GREEDY_TOP1=SimpleNamespace(
                    get=flag
                ),
                SGLANG_DSPARK_DEBUG_CONFIDENCE_METRICS=SimpleNamespace(
                    get=lambda: False
                ),
            ),
            self=worker,
            bs=64,
            batch=batch,
            sampling_info=sampling,
            simulate_bonus_sampling_info=None,
            verify_logits_adjustments_are_noop=lambda _: True,
        )
        check = compile(ast.Expression(predicate), str(path), "eval")
        self.assertTrue(eval(check, namespace))
        for obj, field, value in (
            (worker, "_force_topk", 1024),
            (worker, "_draft_force_topk", 1024),
            (batch, "return_logprob", True),
            (sampling, "is_all_greedy", False),
        ):
            previous = getattr(obj, field)
            setattr(obj, field, value)
            try:
                with self.subTest(field=field):
                    self.assertFalse(eval(check, namespace))
            finally:
                setattr(obj, field, previous)
        flag.return_value = False
        self.assertFalse(eval(check, namespace))

    def test_accept_preserves_force_topk_and_greedy_id_handoffs(self):
        path = COMPONENTS / "dspark_verify.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        owner = next(
            n for n in tree.body if getattr(n, "name", None) == "TargetVerifyExecutor"
        )
        method = next(
            n for n in owner.body if getattr(n, "name", None) == "accept_and_finalize"
        )
        module = ast.parse("from __future__ import annotations")
        module.body.append(method)
        forced = object()
        build_candidates = Mock(return_value=forced)
        accept = Mock(return_value=(object(), object(), object()))
        finalize = Mock()
        bindings = dict(
            accept_draft_tokens=accept,
            build_forced_target_candidates=build_candidates,
            build_accept_outs=finalize,
            SpecTpSyncSite=SimpleNamespace(
                DSPARK_ACCEPT_GREEDY=1, DSPARK_ACCEPT_SAMPLE=2
            ),
        )
        exec(compile(module, str(path), "exec"), bindings)
        executor = SimpleNamespace(
            gamma=3,
            verify_num_draft_tokens=4,
            _block_verification=False,
            _rejection_noise=None,
            _tp_sync=None,
            _simulated_correct_len=None,
            _simulated_bonus_seed=None,
        )
        common = dict(
            folded_accept=False,
            bs=64,
            verify_ids_2d=object(),
            draft_block=object(),
            draft_input=object(),
            layout=None,
            prefix_lens=object(),
            draft_tokens=object(),
        )
        run = bindings["accept_and_finalize"]
        run(
            executor,
            **common,
            target_logits=object(),
            force_topk=1024,
            sampling_info=SimpleNamespace(is_all_greedy=False),
        )
        self.assertIs(accept.call_args.kwargs["forced_target"], forced)
        self.assertIsNone(accept.call_args.kwargs["target_predict"])
        self.assertIs(finalize.call_args.kwargs["forced_target"], forced)
        greedy_ids = (object(), object())
        run(
            executor,
            **common,
            target_logits=None,
            greedy_ids=greedy_ids,
            sampling_info=SimpleNamespace(is_all_greedy=True),
        )
        build_candidates.assert_called_once()
        self.assertIsNone(accept.call_args.kwargs["forced_target"])
        self.assertIs(accept.call_args.kwargs["target_predict"], greedy_ids[0])
        self.assertIs(
            finalize.call_args.kwargs["simulated_torch_predict"], greedy_ids[1]
        )


if __name__ == "__main__":
    unittest.main()
