import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.benchmark.scheduler_decode import (
    initialize_run,
    run_coordinator,
    summarize,
    validate_engine_args,
)
from sglang.srt.managers.scheduler_components import decode_benchmark as bench
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSchedulerDecodeBenchmark(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.config = bench.DecodeBenchmarkConfig(
            run_dir=str(Path(self.directory.name) / "run"),
            ranks=2,
            batch_size=2,
            prefix_tokens=32,
            suffix_tokens=4,
            warmup_steps=2,
            measure_steps=2,
        )
        initialize_run(self.config, leader=True, wait_seconds=1)
        self.scheduler = SimpleNamespace(
            model_config=SimpleNamespace(vocab_size=129280),
            is_generation=True,
            uocr_runtime=None,
            waiting_queue=[],
        )
        self.bench = bench.SchedulerDecodeBenchmark(self.scheduler, self.config, rank=0)
        self.addCleanup(self.bench.close)

    def test_local_warmup_and_distinct_suffixes(self):
        def fake_request(config, rank, rid, tokens, vocab_size, *, warm=False):
            return SimpleNamespace(rid=rid, tokens=tokens, warm=warm)

        def poll():
            self.bench.next_poll = 0
            return self.bench.poll()

        with patch.object(bench, "make_request", side_effect=fake_request):
            self.assertEqual(poll(), [])
            for i in (1, 2):
                (self.config.directory / f"warm-{i}").touch()
                (warm,) = poll()
                self.assertTrue(warm.warm)
                self.assertEqual(len(warm.tokens), 32 + 512)
            (self.config.directory / "submit").touch()
            self.assertEqual(poll(), [])  # Wait for this rank's warm completion.
            warm.finished = lambda: True
            warm.finished_reason = SimpleNamespace(to_json=lambda: {"type": "length"})
            warm.cached_tokens = 32
            warm.output_ids_through_stop = [1000]
            self.bench.record_warm_completion(warm)
            a, b = poll()
            self.assertFalse(a.warm or b.warm)
            self.assertEqual(a.tokens[:32], b.tokens[:32])
            self.assertNotEqual(a.tokens[32:], b.tokens[32:])
            self.assertEqual(len(a.tokens), 36)
            self.assertEqual(poll(), [])

    def test_full_batch_gate_and_gc_overlap(self):
        self.bench.submitted = True
        row = SimpleNamespace(
            rid=f"{bench.DECODE_RID}0",
            return_logprob=True,
            logprob=SimpleNamespace(top_logprobs_num=5),
            cached_tokens=32,
        )
        batch = SimpleNamespace(reqs=[row, row])
        self.bench.record_step(SimpleNamespace(reqs=[row]), 0.0, 0.06)
        self.assertFalse((self.config.directory / "full-0.json").exists())
        self.bench.record_step(batch, 1.0, 0.06)
        self.bench.record_step(batch, 2.0, 0.06)
        self.assertTrue((self.config.directory / "settled-0.json").exists())
        self.bench.measure = True
        self.bench.record_step(batch, 3.0, 0.5)  # Dropped boundary interval.
        self.bench.gc_events.append((4.01, 4.02))
        self.bench.record_step(batch, 4.0, 0.06)
        self.bench.record_step(batch, 5.0, 0.12)
        result = json.loads((self.config.directory / "timing-0.json").read_text())
        result2 = {"rank": 1, "samples": [[0.06, 0], [0.06, 0]]}
        summary = summarize(self.config, [result, result2], 50, 56, 3.25)
        self.assertAlmostEqual(summary["step_ms"], 75)
        self.assertEqual(summary["slow_rank_steps"], 1)
        self.assertEqual(summary["slow_steps_with_local_gc"], 0)
        self.assertAlmostEqual(summary["max_local_gc_overlap_ms"], 10)
        self.assertEqual(summary["full_batch_s"], 50)
        self.assertEqual(summary["measurement_gate_s"], 56)

    def test_cache_miss_and_nonlocal_output_fail(self):
        self.bench.submitted = True
        row = SimpleNamespace(
            rid=f"{bench.DECODE_RID}0",
            return_logprob=True,
            logprob=SimpleNamespace(top_logprobs_num=5),
            cached_tokens=31,
        )
        with self.assertRaisesRegex(RuntimeError, "cached tokens"):
            self.bench.record_step(SimpleNamespace(reqs=[row, row]), 1.0, 0.06)
        for rid in (f"{bench.DECODE_RID}0", f"{bench.WARM_RID}1:0"):
            self.bench.consume_output(SimpleNamespace(rids=[rid]))
        with self.assertRaisesRegex(RuntimeError, "non-benchmark request"):
            self.bench.consume_output(SimpleNamespace(rids=["online"]))

    def test_private_run_and_engine_guards(self):
        initialize_run(self.config, leader=False, wait_seconds=1)
        with self.assertRaises(FileExistsError):
            initialize_run(self.config, leader=True, wait_seconds=1)
        args = SimpleNamespace(
            dp_size=1,
            pp_size=1,
            attn_cp_size=1,
            attn_dp_size=2,
            tp_size=2,
            disaggregation_mode="null",
            disable_radix_cache=False,
            sleep_on_idle=False,
            grpc_port=None,
            encoder_only=False,
            use_ray=False,
            tokenizer_worker_num=1,
            preferred_sampling_params=None,
            decode_log_interval=1,
        )
        validate_engine_args(args)
        args.tp_size = 4
        with self.assertRaisesRegex(ValueError, "attention TP=1"):
            validate_engine_args(args)

    def test_workload_never_submitted_after_warm_cache_miss(self):
        paths = self.config.directory
        with patch(
            "sglang.benchmark.scheduler_decode.read_ranks",
            side_effect=[[], [{"cached_tokens": 0}], [{"cached_tokens": 31}]],
        ):
            with self.assertRaisesRegex(RuntimeError, "shared prefix"):
                run_coordinator(self.config, 1, None)
        self.assertTrue((paths / "warm-1").is_file() and (paths / "warm-2").is_file())
        self.assertFalse((paths / "submit").exists())


if __name__ == "__main__":
    unittest.main()
