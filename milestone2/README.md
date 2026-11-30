# Milestone 2: prefix sharing in a chatbot workload

How to run it: see the [root README](../README.md).

## 1. Problem

When two requests start with the same tokens, vLLM can reuse the KV cache
for the first instead of recomputing it twice. This is called sharing a prefix. In this milestone, we measure how prefix sharing helps a chatbot's efficiency by replaying ShareGPT conversations through our simulator in two ways: **single-turn** (each conversation's first message only, so any reuse is between different users) and **multi-turn** (whole conversations, where each new turn resends the earlier ones). For each, we measure the fraction of every request served from the cache, the number of hits per cache block, and the time between reuses of a block. We also test how varying the **cache size**, **block size** and **eviction policy** affects reuse.

## 2. Metrics

The cache is made of **blocks** of 16 tokens each. A block matches only if its
tokens *and every block before it* match. A **hit** occurs when the leading
blocks of a prompt exist in the cache, so vLLM does not need to recompute them, saving time and energy.
We count them **once, when the request is first scheduled** (we ignore the later steps in decoding).

| Metric | Definition |
| --- | --- |
| Hit fraction | hit blocks × 16 ÷ prompt tokens, per request: the share of prefill skipped. The mean is unweighted (each request counts once) |
| Hits per block | how many requests reused each block |
| Reuse gap | recorded only when a block gets a hit, measured from when it was cached or last hit. Blocks that are never reused have no gap (they show up as 0 hits per block). An evicted block that is requested again is a miss, not a gap |

## 3. Input and assumptions

**Input:** ShareGPT (`ShareGPT_V3_unfiltered_cleaned_split.json`).

**`prepare.py`:**
1. Clean data by only allowing conversations with user and assistant in which conversations alternate between the two.
2. Pick 100 random conversations (default seed 42) → 355 requests in multi-turn.
3. One request per assistant reply, with the prompt being the whole conversation thus far
   (Qwen2.5-0.5B-Instruct chat template).
4. ShareGPT has no timestamps, so new
   conversations arrive at 2/s (Poisson distributed), and a user replies 5 s on average after
   each answer (exponentially distributed). 

| Assumption | Value |
| --- | --- |
| Model | Qwen2.5-0.5B-Instruct (shares a ~1-block system prompt) |
| Context | 8,192 tokens (no conversation was cut) |
| Compute time | none: the simulator answers in ~0.06 s, so a hit saves no time |
| Cache | simulated; 8 GiB = 43,690 blocks (never fills) |

## 4. Changes to vLLM

Same engine as [Milestone 1](../milestone1/README.md). We only added logging
and two eviction policies (yellow boxes):

```mermaid
flowchart TD
    client["run.py"] --> api["OpenAI API server"]
    api --> engine["LLMEngine (engine process)"]
    engine --> sched["Scheduler<br/>runs requests step by step"]
    sched --> alloc["Prefix cache allocator<br/>finds cached blocks, caches new ones"]
    alloc --> ev["Evictor<br/>picks which free block to drop (LRU)"]
    engine --> sim["SimulatorExecutor (Milestone 1)<br/>next token from the trace"]
    sched -.- hitlog["Log three events: admit, evict, prefill (the first time lookup for each request)"]
    alloc -.- cachelog["evicted blocks<br/>Linear-scan lookup"]
    ev -.- pol["FIFO and LFU"]
    classDef ours fill:#fde68a,stroke:#b45309,color:#000
    class hitlog,cachelog,pol ours
```

| Part | Files | Why |
| --- | --- | --- |
| Hit Measurement | `core/scheduler.py` | Logs, once per request at its first schedule, which cached blocks it reused (if any). This is used to calculate hit metrics. |
| Prefix cache lookup and logging | `core/block/prefix_caching_block.py`, `core/block/common.py` | vLLM's binary-search lookup assumes a cached block's parents are cached; FIFO/LFU can break that, so we scan linearly. It also logs every block admitted or evicted to `cache.jsonl`  |
| Eviction Policies | `core/evictor.py` (also `core/block_manager.py`, `core/block/cpu_gpu_block_allocator.py` pass reused blocks so LFU can count hits) | adds FIFO and LFU since vLLM only has LRU |

## 5. How the policies decide

| Policy | Evicts | Notes |
| --- | --- | --- |
| LRU (vLLM's) | the least recently used block | |
| FIFO | the earliest cached block | Reuse doesn't change its place |
| LFU | the block with the fewest hits | Hits are new requests that reused the block (same count as the metric) and resets if the block is evicted. |

## 6. Our code

```
prepare.py → trace → run.py → vLLM + simulator → cache.jsonl → analyze.py
```

- `run.py` starts one server per case (50 runs, ~1.7 h). Replay runs in **real
  time**, because the server and LRU use the real clock.
- `check_conversation.py`: turn 2 reuses exactly turn 1's blocks.

## 7. Results (`m2-results/`)

All numbers are the **mean fraction of each request's prompt served from the
prefix cache** (0 = nothing reused, 1 = the whole prompt reused), averaged over
all requests. For example, 0.726 means that on average
72.6% of each prompt was reused instead of recomputed.

### 7.1 Baseline: large cache (8 GiB, block size 16, LRU), multi-turn

| Metric | Value | Meaning |
| --- | --- | --- |
| Mean hit fraction | **0.726** | On average, 72.6% of each request's prompt came from the cache |
| Highest single request | 0.991 | One request reused 99.1% of its prompt |
| Most-reused block | hit by 354 of 355 requests | Qwen's system prompt, shared by almost every request |

Nothing is evicted at 8 GiB, so LRU, FIFO and LFU give identical results
(0.726), and the baseline figures (`baseline_cdfs.png`, `hit_by_turn.png`)
hold for every policy.

### 7.2 Cache size and eviction policy (multi-turn, block size 16)

| Cache size (blocks) | LRU | FIFO | LFU |
| --- | --- | --- | --- |
| 682 | **0.401** | 0.371 | 0.299 |
| 1,365 | **0.522** | 0.488 | 0.422 |
| 5,461 | **0.726** | 0.707 | 0.700 |
| 10,922 and above | 0.726 | 0.726 | 0.726 |

### 7.3 Block size (LRU)

| Block size (tokens) | Single-turn | Multi-turn, 8 GiB cache | Multi-turn, 0.25 GiB cache |
| --- | --- | --- | --- |
| 8 | **0.346** | **0.764** | **0.561** |
| 16 | 0.231 | 0.726 | 0.522 |
| 32 | 0.000 | 0.652 | 0.440 |

## 8. Interesting observations

- **LRU wins whenever the cache is under pressure** (`cache_size_sweep.png`):
  it keeps the most recently used blocks, which in a chatbot are the
  conversations still in progress. FIFO evicts the oldest blocks, often the
  start of a long conversation that is still active, and LFU evicts a new
  conversation's blocks before they have been reused. From 10,922 blocks up
  nothing is evicted, so all policies tie.
- **LRU at 1 GiB evicts 3,137 blocks yet loses no hits**
  (`cache_size_sweep.png`): it only evicts blocks no one needs again.
- **Single-turn never changes** (0.231 at every size and policy): each request
  grabs the shared system-prompt block before anything is evicted.
- **Smaller blocks catch more reuse** (`block_size.png`): only full blocks
  can be reused, so the partly filled block at the end of each shared prefix is
  lost, and bigger blocks lose more.
- **Block size 32 → single-turn 0:** the shared prompt is just under 32 tokens.
- **Two kinds of requests** (`baseline_cdfs.png`, left): first turns reuse only
  the system prompt (about 0.23), follow-ups reuse almost everything (0.85–0.99).
  Few requests fall in between, so the multi-turn CDF is flat in the middle.
- **Single-turn's CDF shows prompt lengths, not reuse:** 99 of 100 requests hit
  the same single block, so each hit fraction is just 16 ÷ prompt length.
- **Reuse is concentrated** (`baseline_cdfs.png`, middle): in multi-turn, 42% of
  blocks are never reused (mostly each conversation's last turn), while one
  block (the system prompt) is reused by 354 of 355 requests.
- **Reuse gaps follow user behavior** (`baseline_cdfs.png`, right): single-turn
  gaps (median 0.4 s) are the time between new conversations; multi-turn gaps
  (median 4.5 s, up to 27 s) are a user's think time before the next turn.
- **Hit fraction grows with the turn** (`hit_by_turn.png`): 0.23 → 0.85 → over
  0.92 from turn 3, because the new message becomes a smaller share of a prompt
  that carries the whole history.
- **The two single-turn lines in `block_size.png` overlap exactly** (same values
  at 8 GiB and 0.25 GiB), so only one is visible.
- **Sending times are an assumption, but the ranking doesn't depend on them.**
  ShareGPT has no timestamps, so we checked other rates offline
  (`milestone3/adaptivity.py`, `m3-results/adaptivity/m2_chat_timing.csv`). Shorter think times or fewer new conversations mean
  fewer conversations waiting between turns, so less is evicted. At 682
  blocks, LRU's hit fraction is 0.410 with our setting, 0.712 with 0.5 s think
  time and 0.322 with 20 s. LRU is best (or tied) in all 15 combinations we
  tried. FIFO beats LFU except in two cases at 5,461 blocks (20 s think time,
  or 8 new conversations/s). With a big cache the values barely move.

## 9. Choosing the study environment

We pick a representative setting where eviction matters, not one where our
policy looks best:

- **Cache size:** tight (1,365 and 5,461 blocks), because the policy only
  matters under eviction. The Milestone 3 mix needs about 98,000 blocks to
  never evict.
- **Block size:** 16 tokens. It is vLLM's default and balances reuse
  (smaller blocks catch more: 8 / 16 / 32 → 0.764 / 0.726 / 0.652) against
  more blocks to hash and track. Block size was only tested with LRU.
- **Arrival speed:** ShareGPT has no timestamps, so new conversations start
  at 2/s (Poisson) and users reply after an exponential think time with a
  mean of 5 s. Arrival speed acts like cache size: slower turns or more users
  mean more conversations waiting. At 682 blocks, LRU reaches 0.712 / 0.410 /
  0.322 at 0.5 / 5 / 20 s think time (offline), and the ranking holds in all
  15 combinations (`m3-results/adaptivity/m2_chat_timing.csv`).
