# Scheduler-local Decode benchmark

Run this offline benchmark to compare fixed-batch Decode without HTTP admission,
tokenizer-manager handoff, or detokenizer output. It starts a dedicated Engine:
do not point it at a serving instance. Each attention DP rank warms a shared
prefix, enqueues deterministic distinct suffixes through the normal scheduler,
and checks prefix-cache hits before recording its Decode steps. The normal
sampling and top-logprob calculations remain active.

Example for a single node with four attention DP ranks:

```bash
python -m sglang.benchmark.scheduler_decode \
  --run-dir "$BENCH_RUN_DIR" --batch-per-rank 128 --measure-steps 60 \
  --temperature 0.3 --top-p 0.95 --top-k 1024 --top-logprobs 5 --tau 3.25 \
  -- \
  --model-path "$MODEL_DIR" --tp-size 4 --attn-dp-size 4 --ep-size 4 \
  --enable-dp-lm-head --decode-log-interval 1
```

Add the desired model/backend and speculative-decoding engine options after
`--`. The benchmark needs a colocated generation engine with attention TP,
CP and PP each equal to one, radix cache enabled, and enough KV capacity for the
full batch. Set `--token-id-low` and `--token-id-high` for the model's vocabulary,
and choose a prefix length aligned to its cache page size.

For multi-node runs, execute the command on every node with the same benchmark
options and shared, not-yet-created run directory. Supply the usual
`--nnodes`, `--node-rank` and `--dist-init-addr` engine options. The caller must
own the private run directory, and all ranks must see the same files.

`result.json` reports submission-to-full-batch time and the separate
submission-to-measurement gate, plus the mean of rank-local steady-state steps.
The gate follows the requested count of full-batch warm-up steps; each rank
discards the boundary interval and measures the requested number of new steps.
The optional `--tau` only normalizes reported throughput. It does not affect
the engine's sampling or speculative acceptance.
