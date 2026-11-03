# Milestone 2: prefix sharing for a chatbot workload

## What was added

| File | Role |
|---|---|
| `vllm/prefix_tracker.py` | Follows every cached block (create / hit / evict) using vLLM's own content hashes; writes JSONL events |
| `vllm/core/sim_evictors.py` | LRU / LFU / FIFO evictors, swapped into vLLM's prefix cache without editing it |
| `vllm/simulator.py` | M1 simulator + remembers `conv_id` / `turn` of each trace entry |
| `vllm/executor/simulator_executor.py` | M1 executor + calls the tracker, installs the eviction policy |
| `vllm/config.py`, `vllm/engine/arg_utils.py` | Add `--simulator-eviction-policy` and `--simulator-stats-path` |
| `experiments/build_sharegpt_trace.py` | ShareGPT -> chat-templated token-id workloads (single and multi turn) |
| `experiments/client_simulator.py` | **Task 1.** Poisson arrivals, think time between turns, streaming replay |
| `experiments/run_experiment.py` | Starts the server, replays, stops, analyzes one configuration |
| `experiments/analyze_run.py` | **Task 2.** Metrics and figures |
| `experiments/sweep.py`, `plot_sweep.py` | **Task 3.** Cache size x block size x eviction policy |
| `tests/simulator/test_prefix_tracker.py`, `test_m2_experiments.py` | Tests |

## Setup

```bash
uv pip install matplotlib numpy aiohttp huggingface_hub pytest pytest-asyncio
pytest tests/simulator/ -v
```
The `engine`-marked tests run the real vLLM engine with the simulator and
check the tracker against vLLM's own allocator (see "Verified" below).

## Task 1 and 2: replay ShareGPT

```bash
python experiments/build_sharegpt_trace.py --num-conversations 1000 --out-dir data
python experiments/run_experiment.py --workload data/sharegpt_single.jsonl --out results/single_default
python experiments/run_experiment.py --workload data/sharegpt_multi.jsonl  --out results/multi_default
python experiments/analyze_run.py compare single=results/single_default multi=results/multi_default --out figures/task2
```
Defaults: Qwen2.5-0.5B-Instruct (not gated; pass `--model` for Llama-3.2-1B-Instruct
in both the builder and the runner), block size 16, LRU, 8 GiB simulated KV cache,
2 conversations/s, 10 s mean think time. Add `--time-scale 4` to run 4x faster.

Figures: `fig1` request hit-fraction CDF, `fig2` hits per block, `fig3` reuse-gap
CDF, `fig4` hit probability by block index, `fig5` hit fraction by turn,
`fig6` TTFT, `fig7` same-conversation vs cross-conversation hits, `fig8` cache occupancy.
`summary.json` per run has every number (token hit rate, never-reused fraction, gap
percentiles, TTFT...).

## Task 3

```bash
python experiments/sweep.py --data data --results results/sweep --quick -- --time-scale 4
python experiments/plot_sweep.py results/sweep --out figures/task3
```
Capacity is in tokens (`blocks = tokens // block_size`) so the block-size sweep
changes only granularity. vLLM v0 allows block sizes 8, 16, 32, 64, 128.
Keep capacity above `max_model_len` plus the running requests, or requests get rejected.

## Design notes worth putting in the report

* Prompts are chat-templated and tokenized once, then replayed as token ids, so the
  server sees exactly what a chat front-end would send and the template's date
  string cannot drift.
* Turn k+1's prompt contains turn k's prompt and response. Reuse of the response
  works only because vLLM caches blocks filled during decoding too; the tracker models that.
* Block identity is the chained content hash, so a block evicted and recomputed
  starts a new lifetime (hits per block are per lifetime). Blocks still cached when
  the run ends are right-censored.
* Reuse gap = time since the block's previous access (creation or previous hit).
* Same-turn prompts that arrive before the first request finished prefill share
  physical blocks but are not counted as hits, matching vLLM's `computed_block_nums`.
* Reported times are simulated seconds; they depend on the latency knobs
  (`--step-time`, `--prefill-time`, `--decode-time`), so state them in the report.

## Verified on the pinned commit (94d545a)

The assumptions the code makes about vLLM internals hold: `make_evictor` is a
module-level import in `prefix_caching_block` that can be swapped,
`PrefixCachingBlock.hash_block_tokens(is_first, prev_hash, token_ids)` is the
allocator's content hash, and `SequenceData.get_token_ids()` exists.
`tests/simulator/test_prefix_tracker.py::test_engine_tracker_matches_allocator_under_preemption`
checks that the tracker's set of cached blocks equals the allocator's after a
run with heavy preemption, for every eviction policy.

Two cases the tracker handles to stay in sync with the allocator:

* **Preemption (recompute).** A preempted request is prefilled again from
  scratch over prompt + generated tokens. The tracker tracks that prefill's
  hits and new blocks (hit events carry `"p":1`, `analyze_run.py` leaves them
  out of the sharing metrics) but keeps the request's `"r"` record from its
  first prefill. `RequestOutput.num_cached_tokens` reports the last prefill
  instead, so the two differ for preempted requests.
* **Final token.** vLLM never writes a request's last sampled token to the
  block table, so a block completed by that token is never cached. The tracker
  registers a decode block on the step after it fills, which matches this.

Fixed vLLM v0 bug (`vllm/core/block/prefix_caching_block.py`):
`find_cached_blocks_prefix` used a binary search that assumes "if block i is
cached, every earlier block is too". LRU keeps that true, but FIFO and LFU can
evict an early block of a conversation and keep later ones; the binary search
then reported the evicted blocks as cache hits (about 1,500 fake hits per FIFO
run). It is now a linear scan that stops at the first uncached block.
`test_cached_prefix_lookup_stops_at_first_evicted_block` covers it.

Known vLLM v0 quirk: when a preempted request waits, vLLM keeps the cached
token count it computed while waiting (`ComputedBlocksTracker`), even if those
blocks are evicted before the request runs again. vLLM then reports them as
cache hits. The tracker counts these as `tracker_untracked_hits` in
`summary.json`. They appear only under heavy preemption and are a handful per
run.
