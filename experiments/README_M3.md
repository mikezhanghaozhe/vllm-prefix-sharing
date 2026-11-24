# Milestone 3: cache eviction for heterogeneous workloads

## What was added

| File | Role |
|---|---|
| `experiments/build_agentbank_trace.py` | AgentBank -> agent workload (8 environments, per-task system prompt + demos) |
| `experiments/build_ccbench_trace.py` | CC-Bench Claude Code logs -> coding-agent workload (real tool delays) |
| `experiments/build_bailian_trace.py` | Qwen-Bailian production traces (chat / API / thinking / coder) -> workloads with real timestamps |
| `experiments/build_mixed_workload.py` | **Task 2.** Interleaves workloads into one request stream |
| `experiments/workload_common.py` | Shared format, synthetic tokens, helpers |
| `vllm/core/ward.py` | **Task 2.** The WARD policy model (no vLLM dependency) |
| `vllm/core/sim_evictors.py` | `WARDEvictor`; policy specs like `ward:cls=infer` |
| `vllm/prefix_tracker.py` | Per-block workload, chain parent/children, cross-conversation sharing, creation hook |
| `vllm/simulator.py` | Passes the `workload` tag through; interns tokens; skips text keys for long token prompts |
| `experiments/client_simulator.py` | Per-request `delay`, `think_mean`, absolute `arrival_time`; time scaling for all of them |
| `experiments/analyze_run.py` | `by_workload` breakdown in `summary.json` |
| `experiments/offline_cache_sim.py` | Fast offline replay of a run's requests: every policy x capacity, plus Belady's optimum |
| `experiments/m3_experiments.py` | Runs Task 1 and Task 2 (engine runs + offline sweeps), resumable |
| `experiments/plot_m3.py` | Figures and a markdown summary table |
| `tests/simulator/test_m3.py` | 28 tests; the engine tests in `test_prefix_tracker.py` now also cover `ward` |

## Setup and build

```bash
uv pip install matplotlib pyarrow
pytest tests/simulator/ -q                     # 77 tests

python experiments/build_agentbank_trace.py    # data/agentbank.jsonl  (5.5M prompt tokens)
python experiments/build_ccbench_trace.py      # data/ccbench.jsonl    (74 sessions, 26M)
# Bailian: download the four traces (Git LFS) into data/raw/bailian, then per trace:
for t in traceA traceB thinking coder; do
  curl -sL -o data/raw/bailian/qwen_${t}_blksz_16.jsonl \
    https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main/qwen_${t}_blksz_16.jsonl
done
python experiments/build_bailian_trace.py --trace data/raw/bailian/qwen_traceA_blksz_16.jsonl --duration 600 --out data/bailian_chat.jsonl
python experiments/build_bailian_trace.py --trace data/raw/bailian/qwen_traceB_blksz_16.jsonl --duration 600 --out data/bailian_api.jsonl
python experiments/build_bailian_trace.py --trace data/raw/bailian/qwen_thinking_blksz_16.jsonl --duration 600 --out data/bailian_think.jsonl
python experiments/build_bailian_trace.py --trace data/raw/bailian/qwen_coder_blksz_16.jsonl --duration 600 --out data/bailian_coder.jsonl

# Task 2 mix: chat + agent + coding agent + production API traffic, 10 minutes
python experiments/build_mixed_workload.py \
  --component chat=data/sharegpt_multi.jsonl:2 --component agent=data/agentbank.jsonl:1 \
  --component coding=data/ccbench.jsonl:0.1 --component bailian_api=data/bailian_api.jsonl \
  --duration 600 --out data/mixed.jsonl
```

## Run

```bash
python experiments/m3_experiments.py task1 --jobs 2   # 7 workloads x {lru,lfu,fifo,ward}
python experiments/m3_experiments.py task2 --jobs 2   # mix x {lru,lfu,fifo,ward,ward:cls=infer}
python experiments/plot_m3.py                         # figures/m3/*.png + summary.md
```
Engine runs use block size 16 and one cache size for every workload
(`--cache-tokens`, default 256K tokens); only the policy changes. They run in
real time (`--time-scale 1`) because Bailian and CC-Bench carry real timing,
and the M2 report showed that 4x runs can reorder policies. Each run takes
about 10 to 20 minutes. The offline sweep reuses each workload's LRU run as
its timing.

## Workload construction: assumptions to state in the report

* **AgentBank** stores trajectories without the agent's instruction prompt.
  We rebuild one per environment: a fixed ReAct instruction plus 2
  demonstration trajectories of that environment, held out from the replay
  (`--icl-examples`). This creates the cross-trajectory sharing that agent
  frameworks have. Environment latency between steps: Exponential(1 s).
* **CC-Bench** logs lack Claude Code's system prompt and tool definitions,
  but the usage field shows ~12.3K input tokens on every session's first
  call. A shared block of 12,000 synthetic tokens stands in for it. Delays
  between calls are the session's real tool / user times (capped at 300 s).
  Contexts are cut at 32K tokens (Qwen2.5-0.5B's limit), and 74 of the 370
  sessions are used: every call resends the system prompt, so all 370 would
  be 135M prompt tokens.
* **Bailian** has block hashes instead of text. Each hash id becomes 16
  synthetic tokens, so vLLM's content hashes reproduce the production
  sharing exactly. A turn's response is taken from the next turn's prompt
  when it extends this one, so multi-turn reuse of decode blocks works. A
  10-minute window of each trace is used.

## WARD (Workload-Aware Reuse Density), Task 2

Answers to the handout's three questions, and how the policy uses them:

1. **Reuse interval differs by workload.** Chat waits for a human (~10 s,
   and never again after the last turn); agents wait for a tool (~1 s);
   API traffic reuses system prompts across unrelated requests. LRU treats
   "idle for 5 s" the same everywhere. WARD learns, per class, a histogram
   of idle ages at reuse and at eviction, and scores a free block by its
   expected reuses per second of cache it occupies (LHD's hit density,
   NSDI'18). Within a class, blocks stay in LRU order (deepest block first,
   as in vLLM); only the oldest block of each class is scored, and the
   lowest density is evicted. With one class WARD is exactly LRU
   (`ward:cls=none,share=0`, checked by a test).
2. **Reuse portion differs.** Blocks reused across conversations (system
   prompts) and private history are separate classes (`share`).
3. **Which workload a request belongs to:** either the client's tag
   (`cls=tag`), or inferred from the request's first block, which is its
   system prompt / template: the 16 most frequent first blocks are classes
   (`cls=infer`). No client cooperation is needed.

Ghost correction (`ghost`): an evicted block cannot show it would have been
reused, so a recomputed block that WARD evicted is rewritten from an
eviction into a reuse at its true idle age.

Tuning, to disclose: counts halve every 500K observations. This value was
chosen on the mixed workload with synthetic timing, after 50K lost to LRU at
1M tokens (the long-idle buckets that decide evictions in a big cache had too
few samples). Check it on a held-out mix (a different seed or components)
before claiming it generalizes.

## Validation

* Offline vs engine, ShareGPT multi-turn, LRU, 8 GiB cache: 83.93% vs 84.01%
  token hit rate. Offline rankings at 256K match the M2 report (LRU > FIFO > LFU).
* `test_prefix_tracker.py` engine tests pass for `ward`, including the check
  that the tracker's cached blocks equal the allocator's after heavy preemption.
* End-to-end server run with `ward:cls=infer` on the mix: all requests OK,
  tracker consistency counters 0.

## Preliminary offline result (synthetic timing, before the engine runs)

Token hit rate on the mixed workload:

| cache | LRU | FIFO | LFU | WARD | WARD (inferred) | Belady |
|---|---|---|---|---|---|---|
| 128K | 64.9% | 58.1% | 64.9% | 66.7% | 66.8% | 73.3% |
| 256K | 73.3% | 66.0% | 71.1% | 75.1% | 76.1% | 81.4% |
| 512K | 78.6% | 72.0% | 73.7% | 79.1% | 79.4% | 83.1% |
| 1M | 81.2% | 77.1% | 78.2% | 81.4% | 81.3% | 83.1% |

On chat alone, WARD matches LRU, which is already near-optimal there at
256K. Report the engine-timed numbers from `plot_m3.py` in the report;
these are only a first look.
