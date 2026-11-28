# Milestone 3: cache eviction for heterogeneous workloads

Milestone 3 runs on the Milestone 2 simulator: the same server, scheduler,
prefix cache, replay client (`milestone2/run.py`) and measurement
(`milestone2/analyze.py`). It adds more workloads, a simulated GPU step time,
the WARD eviction policy, and an offline simulator for capacity sweeps.

| Handout | Where |
| --- | --- |
| Workloads beyond chat (AgentBank, CC-Bench, Qwen-Bailian) | `experiments/build_*.py` |
| Task 1: best policy per workload, fixed cache and block size | `milestone3/run.py task1` |
| Task 2: mixed workload | `experiments/build_mixed_workload.py`, `milestone3/run.py task2` |
| Task 2: a policy designed for the mix | WARD: `vllm/core/ward.py`, `WARDEvictor` in `vllm/core/evictor.py` |
| Baselines (LRU, LFU for all requests) | `LRUEvictor`, `RankedEvictor` (FIFO, LFU) in `vllm/core/evictor.py` |
| Reuse interval, reuse portion, who reuses (Task 2's questions) | `milestone3/analyze.py` → `workloads.png` |

## 0. Changes to vLLM on top of Milestone 2

| File | Change | Why |
| --- | --- | --- |
| `core/evictor.py` | `WARDEvictor`; `RankedEvictor` (FIFO/LFU) now keeps free blocks in a heap (same order as before); `admit` / `hit` receive the block's hash, its parent's hash and the request | WARD needs each block's workload, prefix root and sharing; M3 traces evict far more often |
| `core/block/common.py` | `set_cache_owner` / `request_tag` | Which request computed a block; workload and conversation from a request ID |
| `core/block_manager.py` | Sets the owner around `allocate`, `append_slots` and `swap_in` | Blocks are cached deep in the allocator, which doesn't know the request |
| `core/block/prefix_caching_block.py` | `admit` events carry `parent_hash` and `owner`; `VLLM_PREFIX_EVICTION_POLICY` accepts options (`WARD:cls=infer`) | Analysis of who reuses whose blocks; WARD variants |
| `executor/simulator_executor.py`, `config.py`, `engine/arg_utils.py` | Simulated step time: `--simulator-step-time`, `--simulator-prefill-time-per-token`, `--simulator-decode-time-per-seq` (prefix-cache hits are free) | Real timestamps and tool delays only mean something if serving takes time; default 0 keeps Milestone 2 unchanged |
| `simulator.py` | Token IDs are interned when the trace loads | CC-Bench has 26M prompt tokens |

Requests are matched to the trace by request ID (Milestone 2's hybrid
lookup). M3 traces repeat prompts with different responses (185 prompts in
the mix), so matching by prompt alone could hand a request another request's
response.

## 1. Build the workloads

Run from the repository root with the virtual environment active. The
AgentBank, CC-Bench and Bailian files in `data/` were built with these
commands. `data/sharegpt_multi.jsonl` (and `data/mixed.jsonl`, which includes
it) came from an older ShareGPT script with its own cleaning; rebuild both
with the commands below so the chat workload uses Milestone 2's cleaning.

```bash
uv pip install pyarrow huggingface_hub

# Chat: Milestone 2's cleaned ShareGPT trace, 1000 conversations
python milestone2/prepare.py ShareGPT_V3_unfiltered_cleaned_split.json data/sharegpt-1000.json \
  --count 1000 --seed 42 --context 8192
python experiments/build_chat_workload.py data/sharegpt-1000.json data/sharegpt_multi.jsonl

python experiments/build_agentbank_trace.py   # data/agentbank.jsonl
python experiments/build_ccbench_trace.py     # data/ccbench.jsonl

# Bailian: download the four traces, then one 10-minute window of each
mkdir -p data/raw/bailian
for t in traceA traceB thinking coder; do
  curl -sL -o data/raw/bailian/qwen_${t}_blksz_16.jsonl \
    https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main/qwen_${t}_blksz_16.jsonl
done
python experiments/build_bailian_trace.py --trace data/raw/bailian/qwen_traceA_blksz_16.jsonl --duration 600 --out data/bailian_chat.jsonl
python experiments/build_bailian_trace.py --trace data/raw/bailian/qwen_traceB_blksz_16.jsonl --duration 600 --out data/bailian_api.jsonl
python experiments/build_bailian_trace.py --trace data/raw/bailian/qwen_thinking_blksz_16.jsonl --duration 600 --out data/bailian_think.jsonl
python experiments/build_bailian_trace.py --trace data/raw/bailian/qwen_coder_blksz_16.jsonl --duration 600 --out data/bailian_coder.jsonl

# Task 2: chat + agent + coding agent + production API traffic, 10 minutes
python experiments/build_mixed_workload.py \
  --component chat=data/sharegpt_multi.jsonl:2 --component agent=data/agentbank.jsonl:1 \
  --component coding=data/ccbench.jsonl:0.1 --component bailian_api=data/bailian_api.jsonl \
  --duration 600 --out data/mixed.jsonl
```

## 2. Run

```bash
python milestone3/run.py task1        # 7 workloads x LRU, FIFO, LFU, WARD
python milestone3/run.py task2        # mix x LRU, FIFO, LFU, WARD, WARD:cls=infer
python milestone3/run.py offline      # every policy at 64K-1M tokens, plus Belady
python milestone3/analyze.py m3-results
```

Each engine case starts its own simulator server and replays the workload in
real time. By default each workload is replayed for a 120-second window
(`--duration`): only requests the trace sends in its first 120 s, at the
workload's own arrival rate, so the cache sees the same load for less time.
Think times and tool delays inside a session are capped at 30 s
(`--max-gap`) so coding sessions keep several steps in the window. Most
cases take 2-5 minutes; Bailian thinking and coder take 9-15 minutes each,
because their responses run to 10K-18K tokens. The whole run (33 cases plus
the offline sweep) took about 3 hours with `--jobs 1`. Use the same `--duration` and
`--max-gap` for `task1`, `task2` and `offline`, so the offline sweep replays
the requests the engine runs did. `--duration 0 --max-gap 0` replays the full
traces instead (about 11-12 hours). Finished cases are skipped, so the runner
can be stopped and resumed. For a quick check, add
`--max-sessions 20 --out m3-smoke`.

| Option | Default | Meaning |
| --- | --- | --- |
| `--cache-tokens` | 262144 | KV cache size for every engine run (block size 16) |
| `--workloads`, `--policies` | all | Restrict Task 1 / the offline sweep |
| `--duration` | 120 | Measurement window per workload (s); 0 = whole trace |
| `--max-gap` | 30 | Cap on think times and tool delays within a session (s); 0 = no cap |
| `--step-time` | 0.008 | Simulated fixed time of a step (s) |
| `--prefill-time` | 5e-5 | Simulated time per prompt token computed (s) |
| `--decode-time` | 1e-4 | Simulated time per decoding sequence per step (s) |
| `--jobs` | 1 | Cases at once. CPU contention shifts timing; use 1 for final numbers |
| `--max-sessions` | all | Only the first N sessions of each workload |

The offline sweep needs each workload's LRU engine run: it replays the same
requests with that run's prefill and finish times, filling decode blocks at
a steady rate in between. It prints the engine's and its own LRU hit rate at
the engine's cache size as a check; in the full run they agree within 0.01
on every workload.

## 3. Outputs (`m3-results/`)

| File | What it shows |
| --- | --- |
| `task1_policies.png` | Task 1: token hit rate per workload and policy, and each policy's difference from LRU |
| `workloads.png` | Task 2's questions, from each workload's LRU run: time between reuses of a block, fraction of each request served from the cache, and whether hit blocks came from the same conversation or another one |
| `task2_mixed.png` | Task 2: the mix's token hit rate per policy, overall and per component |
| `offline.png` | Hit rate against cache size per policy, with Belady's optimum as the upper bound |
| `summary.md`, `summary.csv` | The tables behind the figures, including evictions |
| `task*/<case>/` | Each engine run: `cache.jsonl`, `requests.json`, `config.json`, `server.log`, plus the CSVs `analyze.py` writes |

## 4. WARD (Task 2)

WARD (Workload-Aware Reuse Density) answers the handout's three questions:

1. **Reuse intervals differ by workload.** Chat waits for a person (seconds
   to minutes); agents wait for a tool (about a second); API traffic reuses
   system prompts across unrelated requests. LRU treats "idle for 5 s" the
   same everywhere. WARD learns, per class, how long free blocks stay idle
   before they are reused or evicted, and scores a free block by its expected
   reuses per second of cache it occupies (LHD's hit density, NSDI'18).
2. **Reuse portions differ.** Blocks reused across conversations (system
   prompts) and a conversation's own history are separate classes.
3. **Which workload a request belongs to:** the workload in its request ID
   (`cls=tag`, the default), or inferred from the request's first block,
   which is its system prompt or template (`cls=infer`), so no client
   cooperation is needed.

Within a class blocks stay in LRU order (deepest block first); only the
oldest block of each class is scored. With one class WARD is exactly LRU
(tested). Ghost correction: a block WARD evicted that is computed again
counts as a reuse, so WARD doesn't learn that a class is never reused just
because it evicted it early.

## 5. Assumptions to state in the report

* **AgentBank** has no instruction prompt. Each environment gets a fixed
  ReAct instruction plus two demonstration trajectories held out from the
  replay. Environment latency between steps: Exponential(1 s).
* **CC-Bench** lacks Claude Code's system prompt and tool definitions; one
  shared block of 12,000 synthetic tokens stands in for them (the logs show
  ~12.3K input tokens on every first call). Delays are the sessions' real
  tool and user times (capped at 300 s). Contexts are cut at 32K tokens and
  74 of 370 sessions are used.
* **Bailian** has block hashes, not text. Each hash becomes 16 synthetic
  tokens, so vLLM's hashes reproduce the production sharing exactly. A
  10-minute window of each trace is used.
* **Step time** is a rough model of a 0.5B model on one GPU; hits are free.
* **Window:** each workload is measured over its first 120 s of trace time
  (sessions keep their arrival rate; turns after the window are cut), and
  gaps within a session are capped at 30 s. CC-Bench's real tool delays (up
  to 300 s) are the most affected; its reuse between steps happens sooner
  than in the logs. Blocks still cached when the window ends never get their
  later reuses, which slightly favors policies that keep recent blocks.
* **WARD's decay** (counts halve every 500K observations) was chosen on the
  mixed workload. Check WARD on a mix it wasn't tuned on (another seed or
  other components) before claiming it generalizes.
* The synthetic system prompts (CC-Bench) and Qwen's default system prompt
  (chat) are shared by every request and inflate hit rates; say so when
  comparing workloads.
