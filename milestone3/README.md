# Milestone 3 (experiment branch)

Builds on Milestone 2's server, replay client (`milestone2/run.py`) and
metrics (`milestone2/analyze.py`). No vLLM changes so far.

## Workloads (`prepare_task1.py`)

| Workload | Source | Timing |
| --- | --- | --- |
| `chat` | ShareGPT, M2's 100 conversations (355 requests) | Poisson starts (2/s), think rate 0.2/s |
| `agent` | AgentBank alfworld, webshop, intercode_bash, 100 trajectories (671 requests) | Same as chat |
| `api` | Qwen-Bailian trace B, first 120 s (3,066 requests) | The trace's own timestamps |

AgentBank uses ShareGPT's message format, so it goes through M2's cleaning
unchanged. Bailian stores 16-token block hashes, not text: each hash becomes
16 synthetic token IDs, so identical hashes give identical prompts. Trace B
is 87% `api` and 13% `text` requests. All workloads use block size 16 and an
8,192-token context.

```bash
python milestone3/prepare_task1.py data/ShareGPT_V3_unfiltered_cleaned_split.json \
  data/agentbank data/bailian/qwen_traceB_blksz_16.jsonl runs/m3-task1
```

`data/agentbank/` holds `alfworld.parquet`, `webshop.parquet` and
`intercode_bash.parquet` from [AgentBank](https://huggingface.co/datasets/Solaris99/AgentBank); `data/bailian/` holds trace B from
[qwen-bailian-usagetraces-anon](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon).

## Task 1: best policy per workload (`run_task1.py`, `analyze_task1.py`)

Each workload × LRU, FIFO, LFU × 0.25 GiB (1,365 blocks) and 1 GiB (5,461 blocks).
18 engine runs, about 1 hour. Finished cases are skipped on rerun.

```bash
python milestone3/run_task1.py runs/m3-task1
python milestone3/analyze_task1.py runs/m3-task1
```

| Workload | 0.25 GiB: LRU / FIFO / LFU | 1 GiB: LRU / FIFO / LFU | Best |
| --- | --- | --- | --- |
| chat | 0.519 / 0.495 / 0.419 | 0.726 / 0.707 / 0.700 | LRU |
| agent | 0.705 / 0.632 / 0.479 | 0.779 (no evictions) | LRU |
| api | 0.332 / 0.293 / 0.423 | 0.432 / 0.392 / 0.489 | LFU |

Why (`reuse_by_workload.csv`, 1 GiB): chat and agent reuse their own recent
history (58% and 84% of blocks reused, median gap 4.5 s and 3.2 s), so recency
predicts reuse. API requests share a few hot prefixes (4% of blocks reused,
18.5 hits each, median gap 0.16 s), so frequency predicts reuse.

## Task 2 preparation

**Mixed traces (`mix.py`)**: all three workloads on one timeline, each keeping
its own timing and `chat-`/`agent-`/`api-` request IDs.
`mix_full` has every request; `mix_balanced` keeps every 4th API request.

```bash
python milestone3/mix.py runs/m3-task1 runs/m3-task2
```

**Offline simulator (`offline.py`)**: replays a trace against a block-level
model of vLLM's prefix cache in about a second instead of minutes. It uses
vLLM's block hash, so its blocks match the engine's `cache.jsonl`. It matches
the engine within 0.008 mean hit fraction on all 18 Task 1 cases (engine
run-to-run noise is about 0.003). Use it to try policies, then confirm the
final ones on the engine.

```bash
python milestone3/offline.py runs/m3-task2/mix_full-trace.json --blocks 1365 5461
```

On the mixed traces no baseline wins everywhere: LRU keeps chat and agent
history, LFU keeps hot API prefixes, and the overall winner changes with the
mix and cache size. That gap is what the Task 2 policy should close.

Results go to `runs/m3-task1/` and `runs/m3-task2/` (gitignored).
