# Milestone 3: eviction for mixed workloads

Builds on [Milestone 2](../milestone2/README.md): same simulator server,
replay client (`milestone2/run.py`) and metric (mean fraction of each prompt's
prefill skipped). Detailed tables: [findings/](findings/README.md).

## 1. Problem

From the spec:

- **Task 1:** "experiment with different cache eviction policies across the
  various workloads and determine which policy performs best for each
  workload" (cache size and block size may be fixed).
- **Task 2:** "design an eviction policy that performs best under a mixed
  workload", compared "against the baselines (e.g., LRU and LFU)". It asks how
  workloads differ in reuse time and reuse portion, and "How do I know a
  request belongs to which workload type?"

## 2. Workloads (`prepare_task1.py`, `mix.py`)

| Workload | Source | Requests | Timing |
| --- | --- | --- | --- |
| chat | ShareGPT, Milestone 2's 100 conversations | 355 | Poisson starts (2/s), 5 s think time |
| agent | AgentBank (alfworld, webshop, intercode_bash), 100 trajectories | 671 | Same as chat |
| api | Qwen-Bailian trace B, first 120 s | 3,066 | The trace's own timestamps (spec: use them when given) |

- AgentBank uses ShareGPT's message format, so it goes through Milestone 2's
  cleaning unchanged.
- Bailian has block hashes, not text: each hash becomes 16 synthetic token IDs,
  so identical hashes still give identical prompts.
- Every request ID starts with its workload (`chat-…`, `agent-…`, `api-…`).
  That is how the cache knows a request's workload.
- **Mixed traces:** all three on one timeline. `mix_full` keeps every request
  (API is 75% of them); `mix_balanced` keeps every 4th API request.
- Same settings as Milestone 2: block 16, context 8,192, cache 0.25 GiB
  (1,365 blocks) and 1 GiB (5,461 blocks).

## 3. Task 1: which policy suits which workload

| Workload | 0.25 GiB: LRU / FIFO / LFU | 1 GiB: LRU / FIFO / LFU | Best |
| --- | --- | --- | --- |
| chat | **0.519** / 0.495 / 0.419 | **0.726** / 0.707 / 0.700 | LRU |
| agent | **0.705** / 0.632 / 0.479 | 0.779 (no evictions) | LRU |
| api | 0.332 / 0.293 / **0.423** | 0.432 / 0.392 / **0.489** | LFU |

Why (reuse pattern at 1 GiB):

| Workload | Blocks ever reused | Hits per reused block | Median reuse gap |
| --- | --- | --- | --- |
| chat | 58% | 2.8 | 4.5 s |
| agent | 84% | 4.8 | 3.2 s |
| api | 4% | 18.5 | 0.16 s |

Chat and agent reuse their own recent history, so **recency** predicts reuse.
API requests share a few hot prefixes and use everything else once, so
**frequency** does.

## 4. Task 2: a policy for the mix

On the mix, single-use API blocks push chat and agent history out under LRU,
while LFU throws away fresh history. Our policies (all evict only free blocks;
ties go to the deepest block, as in vLLM's LRU):

| Policy | Rule |
| --- | --- |
| OneShotAPIFirst | Evict API blocks that were never reused first; LRU otherwise |
| FastAge32 | The same, but never-reused API blocks only *age 32× faster*, so they get a short grace period that adapts to how full the cache is |
| LeCaR3 | LeCaR (HotStorage '18): at each eviction, follow LRU, LFU or OneShotAPIFirst, chosen by weights. An expert's weight drops when a block it evicted is needed again |

**Engine results** (mean hit fraction):

| Mix, blocks | LRU | LFU | OneShotAPIFirst | FastAge32 | LeCaR3 | LeCaR3 vs LRU |
| --- | --- | --- | --- | --- | --- | --- |
| balanced, 1365 | 0.331 | 0.340 | 0.376 | 0.381 | **0.394** | +19% |
| balanced, 5461 | 0.550 | 0.471 | 0.553 | 0.568 | **0.579** | +5% |
| full, 1365 | 0.304 | **0.368** | 0.343 | 0.339 | 0.346 | +14% |
| full, 5461 | 0.433 | 0.471 | 0.483 | 0.498 | **0.508** | +17% |

LeCaR3 wins 3 of 4. LFU still wins with a small cache and mostly API traffic.
The offline Belady optimum is 0.06–0.12 higher, so there is room left.

We tried 12 other ideas offline first; the main lessons ([findings](findings/README.md)):

- Hit count alone, or the workload tag alone, doesn't help; together they do.
- Learned reuse odds need reuse *speed* too, or fresh history looks unlikely
  to be reused.
- A fixed grace period collapses in small caches; making it scale with cache
  pressure (FastAge) fixes that.

## 5. Changes to vLLM

Yellow boxes are new in Milestone 3 (Milestone 2's logging and FIFO/LFU stay):

```mermaid
flowchart TD
    client["run_task2.py"] --> api["OpenAI API server"]
    api --> engine["LLMEngine (engine process)"]
    engine --> sched["Scheduler / block manager<br/>allocate blocks for a request"]
    sched --> alloc["Prefix cache allocator<br/>caches new blocks"]
    alloc --> ev["Evictor<br/>picks which free block to drop"]
    sched -.- tag["Tag new blocks with the request's workload"]
    ev -.- pol["WorkloadEvictor:<br/>OneShotAPIFirst, FastAge32, LeCaR3"]
    classDef ours fill:#fde68a,stroke:#b45309,color:#000
    class tag,pol ours
```

| File | Change |
| --- | --- |
| `core/block/common.py` | `set_cache_owner(request_id)` remembers the current request's workload |
| `core/block_manager.py`, `core/scheduler.py` | Call it before allocating (prefill) and appending (decode) |
| `core/evictor.py` | `WorkloadEvictor`: the three policies, using heaps so each eviction stays fast. `admit()` also receives the block's hash (for LeCaR3's ghost lists) |
| `core/block/prefix_caching_block.py` | Pass that hash to `admit()` |

About 140 lines, nearly all in `WorkloadEvictor`. Pick a policy with
`VLLM_PREFIX_EVICTION_POLICY=ONESHOT|FASTAGE|LECAR3`.

## 6. Our code

```
prepare_task1.py → workload traces → run_task1.py / analyze_task1.py   (Task 1, engine)
                 → mix.py → mixed traces → task2_offline.py             (Task 2, offline, ~40 s)
                                         → run_task2.py                 (Task 2, engine, ~75 min)
```

| File | Role |
| --- | --- |
| `prepare_task1.py` | Build the chat, agent and api traces |
| `run_task1.py`, `analyze_task1.py` | Task 1 engine runs and tables |
| `mix.py` | The two mixed traces |
| `offline.py` | Offline cache simulator and every policy we tried |
| `task2_offline.py` | All policies × all traces × both cache sizes |
| `run_task2.py` | The finalists on the engine, compared with offline |

**Offline simulator:** a block-level copy of vLLM's prefix cache (same block
hash, same eviction rules) that replays a trace in about a second instead of
minutes. Each policy is a small class with five hooks (`freed`, `reused`,
`evicted`, `returned`, `victim`).

**Adding a policy:** add it to `offline.py` (a rank function in `RANKS`, or a
class in `make_policy`) and to `task2_offline.py`'s list; if it looks good,
add it to `WorkloadEvictor` and `run_task2.py`.

## 7. What we tested

| Check | Result |
| --- | --- |
| Offline simulator vs engine, 18 Task 1 cases (3 workloads × LRU/FIFO/LFU × 2 sizes) | Every mean hit fraction within 0.008 (engine noise is about 0.003) |
| Engine LFU picks the right block | Logged every eviction: 3,987 of 3,987 chose the deepest of the least-hit free blocks |
| New evictors vs offline, small mixed trace | Within 0.013 |
| Finalists on the engine, 20 runs | Within 0.014 of offline; same ranking |
| LeCaR3 randomness | 5 seeds vary by at most 0.009 |
| vLLM block tests after changing `admit()` | 378 passed |

## 8. Run it

Inputs in `data/` (ShareGPT as in Milestone 2; `data/agentbank/` with
`alfworld.parquet`, `webshop.parquet`, `intercode_bash.parquet` from
[AgentBank](https://huggingface.co/datasets/Solaris99/AgentBank);
`data/bailian/qwen_traceB_blksz_16.jsonl` from
[qwen-bailian-usagetraces-anon](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon)).
Outputs go to `runs/`; small final results are committed in `findings/`.

```bash
python milestone3/prepare_task1.py data/ShareGPT_V3_unfiltered_cleaned_split.json \
  data/agentbank data/bailian/qwen_traceB_blksz_16.jsonl runs/m3-task1
python milestone3/run_task1.py runs/m3-task1          # 18 engine runs, ~1 h
python milestone3/analyze_task1.py runs/m3-task1
python milestone3/mix.py runs/m3-task1 runs/m3-task2
python milestone3/task2_offline.py runs/m3-task1 runs/m3-task2   # all policies offline
python milestone3/run_task2.py runs/m3-task2           # 20 engine runs, ~75 min
```
