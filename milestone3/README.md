# Milestone 3: evict what won't come back

**A learned eviction policy for mixed LLM traffic.** Builds on
[Milestone 1](../milestone1/README.md) (simulator inside vLLM) and
[Milestone 2](../milestone2/README.md) (chatbot replay, hit metric, FIFO/LFU).
Results: [m3-results/](../m3-results/README.md). How to run: [appendix](#appendix-code-and-how-to-run-it).

| Section | Question | Source |
| --- | --- | --- |
| [0. Setup](#0-setup) | What data, what environment, which tools, and why? | — |
| [1. Task 1](#1-task-1-how-the-workloads-differ) | How does each workload reuse the cache? | Engine |
| [2. Task 2](#2-task-2-a-policy-for-the-mix) | Which policy works best on the mix, if we know each request's workload? | Offline (design), engine (confirm) |
| [3. Stress test](#3-stress-test-does-lecar3-adapt) | Does the chosen policy hold beyond the setup it was designed in? | Offline (144 environments) + engine (12 environments) |

**Engine** = real vLLM (API server, scheduler, prefix cache, evictor) with the
GPU replaced by our trace simulator. **Offline** = a Python copy of vLLM's
prefix cache that runs in seconds (section 0.4).

## The problem

- **Task 1:** experiment with different cache eviction policies across
  the various workloads and determine which policy performs best for each
  workload.
- **Task 2:** design an eviction policy that performs best under a
  mixed workload.
  - "What is the difference in their KV cache reusing time interval?"
  - "What is the difference in their KV cache reusing portion?"
  - "How do I know a request belongs to which workload type?" (We assume we know the workload type)

**Metric** (as in Milestone 2): the cache is made of 16-token blocks, and a
block only matches if everything before it matches too. A request's hits are
the leading blocks of its prompt that are already cached, counted once when it
is first scheduled.

| Metric | Definition | Answers |
| --- | --- | --- |
| **Hit fraction** (main) | hit blocks × 16 ÷ prompt tokens, averaged over requests | how much prefill is skipped |
| Share of blocks reused | blocks hit at least once ÷ all blocks created | "reusing portion" |
| Hits per reused block | mean hits among blocks hit at least once | how hot the reused blocks are |
| Reuse gap (median, P90) | time between two uses of the same cached block. Median: half of the gaps are shorter. P90 (90th percentile): 90% of the gaps are shorter, so it shows the long tail | "reusing time interval" |

On a mix we report the hit fraction overall and per workload.

- **Gains are in percentage points:** 100 × the difference in mean hit
  fraction (0.508 vs 0.433 = +7.5 points), computed from the CSVs before
  rounding (`points.py`).
- **Best baseline** means the best of LRU, FIFO and LFU in that environment.
- **Where numbers come from:** headline numbers use one sample (seed 42).
  They were re-tested offline on 5 held-out samples (seeds 1–5) and on the
  engine on seed 1 (section 3).

## 0. Setup

### 0.1 Three workloads and how we prepare them (`prepare_task1.py`)

| Workload | Source (from the spec's list) | What a request is | Requests |
| --- | --- | --- | --- |
| **chat** | ShareGPT, Milestone 2's 100 conversations | one turn; prompt = all earlier turns | 355 |
| **agent** | [AgentBank](https://huggingface.co/datasets/Solaris99/AgentBank): alfworld, webshop, intercode_bash, 100 trajectories | one agent step; prompt = task + all earlier steps | 671 |
| **api** | [Qwen-Bailian](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon) trace B, first 120 s | one independent API call | 3,066 |

- **chat and agent:** AgentBank uses ShareGPT's format, so both go through
  Milestone 2's cleaning (user/assistant only, alternating, Qwen chat
  template, stop at the context limit). Neither has timestamps: new
  conversations start at 2/s and the next turn comes 5 s after each answer on
  average (Poisson). Agent uses the same timing as chat in sections 1–2;
  section 3 also tests an agent whose environment answers in 0.5 s. The 100
  agent trajectories follow the task sizes (about 49 webshop, 48 alfworld,
  3 intercode_bash).
- **api:** Bailian has no text, only one hash per 16-token block, so each hash
  becomes 16 synthetic token IDs: 2 encode the hash (`h // 30000`,
  `h % 30000`, offset by 1000) and 14 are the same filler. The prompt is then
  cut to the row's `input_length`. Same hash gives the same tokens, so the
  trace's sharing is kept exactly. It uses the trace's real timestamps. The
  window has no follow-up turns, so every row is one call. The same rebuilt
  trace feeds the offline and engine runs. The six steps (window, labels,
  dropped rows, tokens, responses, timing) are listed in `prepare_task1.py`.

### 0.2 Mixing them (`mix.py`)

All three on one timeline from 0; each conversation keeps its own timing.

| Mix | Requests | chat | agent | api | Role |
| --- | --- | --- | --- | --- | --- |
| `mix_full` | 4,092 | 355 (9%) | 671 (16%) | 3,066 (75%) | API at its real rate (similar time span) |
| `mix_balanced` | 1,793 | 355 (20%) | 671 (37%) | 767 (43%) | a re-balanced workflow|

- **Why two mixes.** API has 3× as many requests as the other two combined in a similar time span,
  only because we sample chat and agent by conversation (100 each) and API by
  time (120 s). In `mix_full` it dominates the mean hit fraction (each request
  counts once), so a policy that suits API can win for that reason alone.
  `mix_balanced` checks that a policy helps all three.
- **How `mix_balanced` thins API:** it keeps every 4th row with timestamps
  unchanged, which is even over time and doesn't alter any reuse gap.
  - **Why not a 40 s window instead:** chat and agent run from 0 to 160 s and
    0 to 204 s, and more than half of their requests arrive after 40 s, so
    they would mostly run alone. Thinning keeps API alongside 90–97% of them.
  - **Side effect:** fewer requests share each prefix and there is a small chance that picking 4th request creates biased dataset.

### 0.3 The environment we control, and why

| Setting | Value | Why |
| --- | --- | --- |
| Model | Qwen2.5-0.5B-Instruct | sets bytes per block; only its tokenizer is used |
| Context | 8,192 tokens | as in Milestone 2; drops 10 of 3,076 API rows, cuts no conversation |
| Block size | 16 tokens | fixed |
| **Cache** | **1,365 blocks** (0.25 GiB, tight) and **5,461** (1 GiB, roomy) | `mix_full` would need about 98,000 blocks to evict nothing, so the cache must always choose. Milestone 2's 8 GiB never fills, and then no policy matters. Larger caches are tested in section 3 |
| Compute time | none | no latency in simulator |
| **Workload tag** | yes, from the request ID (`chat-…`, `agent-…`, `api-…`) | lets a policy treat workloads differently; section 1 says what a real server would use |

### 0.4 Two simulators, two jobs

| | Engine | Offline (`offline.py`) |
| --- | --- | --- |
| What it is | real vLLM, GPU replaced by a trace lookup (Milestone 1) | a block-level Python copy of vLLM's prefix cache (same hash, same eviction rules) |
| Speed | 2–5 min per run (real time) | about 1 s per run |
| Greedy reference (Belady) | no: needs future requests | yes |
| Used for | every headline number; confirming finalists | designing policies; sweeping environments |

The offline simulator walks through requests in time order: it hashes each
prompt like vLLM, counts the leading cached blocks as hits, adds the missing
blocks (evicting with the policy when full), and frees a request's blocks when
it finishes. We have tested it against vLLM and the errors are very minor and acceptable for quick experiments: within 0.014 on the Task 2 engine runs, and a median gap of 0.002 over 60 stress-test engine runs (largest 0.032, for LFU), with no ranking changed.

### 0.5 Baselines and a greedy reference

| Policy | Evicts | Role |
| --- | --- | --- |
| **LRU** | the free block used least recently (vLLM's default) | baseline |
| **FIFO** | the free block cached earliest | baseline |
| **LFU** | the free block with the fewest hits | baseline |
| **Belady** | the free block whose next use is furthest in the future | greedy reference, offline only |

Ties go to the deepest block, as in vLLM's LRU. Belady evicts the block needed
furthest ahead. That is optimal when blocks are independent, but not proven
optimal here (a block counts only if every block before it hits), so a better
policy could exist.

## 1. Task 1: how the workloads differ

**Hit fraction per workload (engine):**

| Workload | 1,365 blocks: LRU / FIFO / LFU | 5,461 blocks: LRU / FIFO / LFU | Best |
| --- | --- | --- | --- |
| chat | **0.519** / 0.495 / 0.419 | **0.726** / 0.707 / 0.700 | LRU |
| agent | **0.705** / 0.632 / 0.479 | 0.779 / 0.779 / 0.779 (never evicts) | LRU |
| api | 0.332 / 0.293 / **0.423** | 0.432 / 0.392 / **0.489** | LFU |

![Task 1 policies](../m3-results/task1/task1_policies.png)

**Reuse pattern** (5,461 blocks, LRU):

![Reuse by workload](../m3-results/task1/reuse_by_workload.png)

| Workload | Median reuse gap | P90 reuse gap | Share of blocks reused | Hits per reused block |
| --- | --- | --- | --- | --- |
| chat | 4.5 s | 12.4 s | 58% | 2.8 |
| agent | 3.2 s | 10.6 s | 84% | 4.8 |
| api | **0.16 s** | 2.7 s | **4%** | **18.5** |

1. *Reusing time interval:* chat and agent reuse a block after one think
   time (median 3–5 s), when the next turn needs the history. API reuse is
   either almost immediate (0.16 s, other callers sending the same prefix)
   or never.
2. *Reusing portion:* chat and agent reuse most blocks (58%, 84%) a few
   times each. API reuses only 4%, but those are very hot (18.5 hits each:
   shared system prompts and templates); 96% are used once.
3. *Which workload a request belongs to:* here, the request ID prefix our
   client sets. A real server would use what it already has (API key or
   tenant, endpoint, a client header), or learn from behavior without any tag
   (section 2.2, LeCaR).

**Meaning:** chat and agent reuse their own recent history, so recency
predicts reuse (LRU). API shares a few hot prefixes (probably system prompt) and uses everything
else once, so frequency predicts reuse (LFU). The same rule has opposite
effects: LFU is the best policy for API and the worst for agent (0.479 vs
0.705 at 1,365 blocks), because a turn's newest blocks have 0 hits yet are exactly what the
next turn needs.

## 2. Task 2: a policy for the mix

### 2.1 What goes wrong on the mix

**Noisy neighbors.** Chat alone at 5,461 blocks with LRU: 0.726. Chat inside
`mix_full`, same cache and policy: 0.404. API sends ~25 requests/s, 96% of its
blocks are never reused, and LRU treats each of them like fresh chat history
that will be needed in ~4 s, so they push the history out. LFU protects
API's hot prefixes but throws away fresh history.

### 2.2 Our policies (tested offline)

Each policy fixes the previous policy's weakness. All results are in
[m3-results/](../m3-results/README.md) (`task2/`); Belady is a greedy reference.

| Step | Policy | Rule | What it fixes | What it lacks |
| --- | --- | --- | --- | --- |
| 1 | **OneShotAPIFirst** | evict API blocks with 0 hits first (least recently used first), then LRU for the rest (API + chat + agent) | API floods the cache with blocks that are never reused (96% of API blocks are used once) | rigid: an API prompt that another caller would reuse 0.2 s later is evicted at once, so API falls below LRU (0.417 → 0.404, full mix, 5,461 blocks) |
| 2 | **FastAge (k = 32)** | never-hit API blocks age k× faster: evicted once k × idle time exceeds the oldest other block's idle time | gives a grace period that scales with cache pressure: long when the cache is roomy (the oldest block is old), short when it is tight | k must encode how fast API is reused relative to chat (we set it from Task 1: 4.54 s ÷ 0.155 s ≈ 29 → 32), so each deployment needs an estimate of its mix |
| 3 | **LeCaR** | at each eviction, follow LRU or LFU, picked at random by learned weights; an expert whose evicted block is needed again loses weight | learns the balance online instead of setting k; no tag | its experts know nothing about one-shot API blocks |
| 4 | **LeCaR3** | LeCaR with a third expert, OneShotAPIFirst | combines the learning with the hand rule; can lean towards LFU when API dominates | uses the tag (through its third expert) |

Checks along the way:
- **Step 1's two halves fail on their own.** **ProtectReused** (hit count
  only) evicts blocks with 0 hits from any workload first, so it throws out a
  chat turn's newest history. **APIFirst** (tag only) evicts every API block
  first, so it throws out API's hot prefixes. Only together do they work.
- **Step 2 doesn't depend on the exact k.** We also ran FastAge with k = 8
  and k = 128 (4× smaller and larger). In every case their hit fraction is
  within 0.7 points of k = 32's, so a rough estimate of k from Task 1 is enough.
- **No fixed rule wins everywhere** (LFU wins one case below), which is why
  steps 3–4 learn the balance.
- **No tuning for steps 3–4.** LeCaR's learning rate (0.45) and discount
  (0.005^(1/cache size)) come from its paper.

**Offline, mean hit fraction:**

| Mix, blocks | LRU | LFU | OneShotAPIFirst | FastAge32 | LeCaR | LeCaR3 | Belady |
| --- | --- | --- | --- | --- | --- | --- | --- |
| balanced, 1365 | 0.334 | 0.337 | 0.382 | 0.382 | 0.379 | **0.399** | 0.537 |
| balanced, 5461 | 0.549 | 0.472 | 0.558 | 0.567 | **0.575** | 0.574 | 0.638 |
| full, 1365 | 0.304 | **0.367** | 0.348 | 0.341 | 0.347 | 0.348 | 0.465 |
| full, 5461 | 0.434 | 0.457 | 0.484 | 0.498 | 0.483 | **0.502** | 0.581 |

We pick **LeCaR3**: best or within 0.001 of the best in 3 of 4 cases. The
exception is a tight cache with mostly API traffic, where plain LFU wins.

**Note: LeCaR3's decisions swing a lot.** High learning rate introduces quick change in the leading policy and dominating weights.
- **Shares:** OneShotAPIFirst makes 40–48% of evictions, LFU 25–46%, and
  LRU 14–29%.
- **Winner-take-all:** at almost any moment one expert holds 0.95–1.0 of
  the weight, and the leader flips several times per run, mostly between
  OneShotAPIFirst and LFU.
- **Why:** LeCaR's learning rate (0.45, from its paper) is large. Each time
  a block an expert evicted is requested again, that expert's weight drops
  sharply, so control moves quickly to whichever rule is making fewer
  mistakes at the moment.

The final hit fraction is still stable: over 5 random seeds it varies by at
most 0.009. A smaller learning rate might switch less, but we didn't tune it.

### 2.3 On the real server

The finalists run as a vLLM evictor (yellow boxes are new in Milestone 3):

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

| File | Change | Why it is needed |
| --- | --- | --- |
| `core/block/common.py` | `set_cache_owner(request_id)` remembers the current request's workload | the evictor only sees block IDs, never the request |
| `core/block_manager.py`, `core/scheduler.py` | one call each, before allocating (prefill) and appending (decode) | the two places new blocks are created |
| `core/evictor.py` | `WorkloadEvictor`: the three policies | vLLM has only LRU (plus our FIFO/LFU) |
| `core/block/prefix_caching_block.py` | pass the block's hash to `admit()` | LeCaR3 remembers evicted blocks by hash (block IDs get reused) |

vLLM's default path is untouched unless `VLLM_PREFIX_EVICTION_POLICY=ONESHOT|FASTAGE|LECAR|LECAR3` is set (`LECAR` is plain LeCaR, for comparison).

**Engine, mean hit fraction (24 runs: 4 settings × 6 policies; each cell is
one run's mean over its requests):**

| Mix, blocks | LRU | LFU | OneShotAPIFirst | FastAge32 | LeCaR | LeCaR3 | LeCaR3 vs LRU (points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| balanced, 1365 | 0.331 | 0.340 | 0.376 | 0.381 | 0.377 | **0.394** | +6.3 |
| balanced, 5461 | 0.550 | 0.471 | 0.553 | 0.568 | 0.576 | **0.579** | +2.8 |
| full, 1365 | 0.304 | **0.368** | 0.343 | 0.339 | 0.342 | 0.346 | +4.2 |
| full, 5461 | 0.433 | 0.471 | 0.483 | 0.498 | 0.481 | **0.508** | +7.5 |

- **Same ranking as offline**, every value within 0.014 of it.
- **The overall gain is modest (+3 to +8 points); the large effect is per
  workload.** Full mix, 5,461 blocks: chat 0.404 → 0.587 (+18.3 points),
  agent 0.525 → 0.716 (+19.1), and API doesn't lose (0.416 → 0.454, +3.7).
- **How much is the tag worth?** LeCaR3 vs plain LeCaR on the engine: +1.7
  and +2.7 points where chat and agent history is under pressure (balanced
  1,365; full 5,461), +0.3 and +0.5 in the other two. Across all stress-test
  environments it averages +0.3 points, and at most about +1 for any API
  share and cache size (section 3.3).
- **These gains are for tight caches.** Section 3 shows how they shrink as
  the cache grows.

### 2.4 Related work

LeCaR3 is **LeCaR (HotStorage '18) with one extra, workload-aware expert**.
The learning algorithm isn't new; what we add is the measurement (section 1),
the expert derived from it, and evidence on vLLM and across environments.

- **CACHEUS (FAST '21)**, closest in method: also adds experts to LeCaR, but
  for generic access patterns (scans, churn), not workloads.
- **KVCache Cache in the Wild (ATC '25)**, closest in domain: the paper behind
  the Bailian trace. It builds a workload-aware KV-cache policy by hand from
  measured reuse statistics (like FastAge); LeCaR3 learns online instead.
- **2Q (VLDB '94), S3-FIFO (SOSP '23):** new blocks go first unless reused
  ("one-hit wonders"), the idea behind OneShotAPIFirst, applied there to all
  traffic rather than one workload.

## 3. Stress test: does LeCaR3 adapt?

`adaptivity.py`, offline, results in `m3-results/adaptivity/` (12 of these environments are rerun on the engine in 3.5). LeCaR3 is
frozen and compared with LRU, FIFO, LFU and plain LeCaR on 5 **held-out
samples** (seeds 1–5 for chat and agent, each with a different Bailian
window), across **144 environments**:

| Factor | Values | What it changes |
| --- | --- | --- |
| API share of requests | 0 / 25 / 50 / 75% | how much single-use traffic floods the cache |
| chat and agent start rate | 1 / 2 / 4 new conversations per second | how many conversations are alive at once |
| think time, chat / agent | 1/1, 5/5, 20/20, 5/0.5 s | how long history waits for its next use (5/0.5: an agent whose environment answers fast) |
| cache | 1,365 / 5,461 / 16,384 blocks | cache pressure (16,384 = 262,144 tokens) |

Scaling every time by one factor barely changes the eviction order, so start
rate and think time are varied separately.

### 3.1 Did we overfit? Held-out samples at our main conditions

Same start rate (2/s) and think time (5 s) as in section 2, but new data. API
shares of 50% and 75% are close to `mix_balanced` (43%) and `mix_full` (75%).

| API share, blocks | LRU | LFU | LeCaR | LeCaR3 | LeCaR3 vs LRU (points) | Samples where LeCaR3 ≥ best baseline |
| --- | --- | --- | --- | --- | --- | --- |
| 50%, 1,365 | 0.266 | 0.301 | 0.306 | **0.322** | +5.6 | 5/5 |
| 50%, 5,461 | 0.472 | 0.427 | 0.510 | **0.519** | +4.6 | 5/5 |
| 75%, 1,365 | 0.238 | **0.319** | 0.278 | 0.289 | +5.1 | 0/5 (LFU wins) |
| 75%, 5,461 | 0.389 | 0.418 | 0.435 | **0.456** | +6.7 | 5/5 |

The same picture as the original sample: large gains over LRU, best in 3 of
4, and LFU still wins with a tight cache and mostly API.

### 3.2 Does it adapt? All 144 environments

![LeCaR3 vs best baseline](../m3-results/adaptivity/adaptivity.png)

Each panel: think time (row) × cache (column); x = API share; one line per
start rate; y = LeCaR3 minus the best baseline in that environment, in
points (mean ± std over the 5 samples).

| Grouped by | LeCaR3 vs LRU, points (mean) | vs best baseline, points: mean (worst) |
| --- | --- | --- |
| Cache 1,365 / 5,461 / 16,384 | +3.3 / +2.4 / +0.7 | +1.6 (−3.0) / +1.9 (−0.5) / +0.5 (−0.1) |
| API share 0 / 25 / 50 / 75% | +0.6 / +1.5 / +2.6 / +3.7 | +0.6 / +1.5 / +2.1 / +1.1 (−3.0) |
| Think 1/1, 5/5, 20/20, 5/0.5 s | +1.3 / +2.7 / +3.1 / +1.3 | +0.9 / +1.5 / +2.0 / +0.9 |
| Start rate 1 / 2 / 4 per s | +2.0 / +2.2 / +2.2 | +1.3 / +1.4 / +1.3 |

- **It never collapses.** LeCaR3 is at least as good as LRU in 129 of 144
  environments and never more than 0.5 points worse. It is within 1 point of
  the best baseline in 138 of 144.
- **How much it gains depends on the environment:**
  - **Cache pressure matters most:** +3.3 → +0.7 points over LRU as the
    cache grows. When little must be evicted, all policies look alike.
  - **More API traffic, more to gain** (+0.6 → +3.7 points): more
    single-use blocks to evict first.
  - **Longer think times help it** (+1.3 points at 1 s vs +2.7–3.1 at
    5–20 s): history waits longer, so LRU loses it more easily. A fast agent
    (5/0.5 s) halves the gain (+2.7 → +1.3).
  - **The start rate barely matters** (+2.0 to +2.2 points).
- **The one weak spot:** a tight cache (1,365 blocks), 75% API and think times
  of 5 s or more. LFU is ahead there by 1.5–3.0 points (6 of 144
  environments). LeCaR3 leans towards LFU, but not fully. With a fast agent
  the gap shrinks to at most 0.5 points.

### 3.3 How much is the tag worth? LeCaR3 vs LeCaR

Mean gain of LeCaR3 over plain LeCaR (which has no tag), in points, averaged
over start rates and think times:

| API share | 1,365 blocks | 5,461 blocks | 16,384 blocks |
| --- | --- | --- | --- |
| 0% | −0.5 | −0.2 | 0.0 |
| 25% | +0.6 | +0.2 | 0.0 |
| 50% | +0.8 | +0.6 | 0.0 |
| 75% | +0.7 | +1.1 | +0.1 |

The tag adds **about +0.5–1 point when there is API traffic and the cache is
under pressure** (up to +2.2 in a single environment), and nothing otherwise.
With no API traffic, the third expert only duplicates LRU and costs up to
0.5 points. Most of LeCaR3's gain over LRU comes from LeCaR's learning itself.

### 3.4 Our timing assumptions

- **Milestone 2's chat** (`m2_chat_timing.csv`): with 0.5–20 s think times
  and 0.5–8 new conversations/s, LRU is best or tied in all 15 combinations.
  Hit fractions move a lot in small caches (0.32–0.71 at 682 blocks).
- **A fast agent** (the 5/0.5 s row above, offline) halves LeCaR3's gain
  over LRU (+2.7 → +1.3 points), but LeCaR3 never falls more than 0.5 points
  below the best baseline.

### 3.5 On the engine

`run_adaptivity.py`, results in `m3-results/adaptivity_engine/`. One held-out
sample (seed 1). Around a centre point (50% API, 2/s, 5 s think time, 5,461
blocks) one factor changes at a time, plus the weak spot found offline; each
environment runs LRU, FIFO, LFU, LeCaR and LeCaR3 (60 engine runs).

All columns are in points.

| Environment (rest as the centre) | LeCaR3 vs LRU: engine (offline) | vs best baseline: engine (offline) | vs LeCaR (engine) |
| --- | --- | --- | --- |
| Centre | +4.1 (+3.2) | +4.1 (+3.2) | +1.7 |
| API 0% | +0.1 (+0.2) | +0.1 (+0.2) | +0.1 |
| API 25% | +0.8 (+0.1) | +0.8 (+0.1) | +0.1 |
| API 75% | +6.6 (+6.3) | +3.3 (+3.6) | +1.8 |
| Start 1/s | +3.4 (+2.9) | +3.4 (+2.9) | +1.4 |
| Start 4/s | +4.5 (+3.8) | +4.5 (+3.8) | +0.5 |
| Think 1/1 s | +0.5 (+0.3) | +0.5 (+0.3) | −0.4 |
| Think 20/20 s | +7.9 (+6.6) | +7.9 (+6.6) | +3.5 |
| Think 5/0.5 s (fast agent) | +1.0 (+1.0) | +1.0 (+1.0) | −0.4 |
| 1,365 blocks | +5.0 (+4.3) | +2.8 (+3.0) | +1.2 |
| 16,384 blocks | +0.2 (+0.2) | +0.2 (+0.2) | +0.1 |
| 75% API, 1,365 blocks (weak spot) | +3.5 (+3.9) | **−4.3** (−4.1) | −0.6 |

![Stress test on the engine](../m3-results/adaptivity_engine/adaptivity_engine.png)

- **The engine confirms the offline picture.** LeCaR3 beats LRU in all 12
  environments and the best baseline in 11; the weak spot (tight cache,
  mostly API) reproduces, with LFU ahead by 4.3 points (0.325 vs 0.282).
- **Same trends:** the gain grows with API share and with longer think
  times, shrinks with a roomy cache or fast replies, and the start rate
  matters little.
- **The tag on the engine:** LeCaR3 vs LeCaR ranges from −0.6 to +3.5 points. It
  helps most when history waits long (20 s) or API dominates, and costs a
  little when replies are fast.
- **Offline vs engine:** median gap 0.002; 57 of 60 runs within 0.015. The
  three larger gaps are LFU runs (engine up to 0.032 higher), and no ranking
  changes.
- These runs used a teammate's machine; an earlier 4-run spot check on
  another held-out setting (50% API, 2,730 blocks) agreed with offline within
  0.003.

## Limitations

See the root [README](../README.md#5-limitations). The ones that matter most
here: chat and agent timing is our assumption; the API trace is rebuilt from
hashes; the 144-environment stress test is offline (12 environments were
rerun on the engine on one held-out sample); and the gains
are large only when the cache is under pressure.

**Ablation gap:** we did not test a fixed tag-split rule (API by LFU,
conversations by LRU) or LeCaR3 with frozen weights, so we can't yet separate
the value of the tag-aware rules from the value of learning.

## Appendix: code and how to run it

```
prepare_task1.py → workload traces → run_task1.py / analyze_task1.py   (Task 1, engine, ~1 h)
                 → mix.py → mixed traces → task2_offline.py             (Task 2, offline, ~25 s)
                                         → run_task2.py                 (Task 2, engine, ~90 min)
adaptivity.py                                                           (stress test, offline, ~15 min)
run_adaptivity.py                                                       (stress test, engine, ~4.5 h)
```

| File | Role |
| --- | --- |
| `prepare_task1.py` | build the chat, agent and api traces |
| `run_task1.py`, `analyze_task1.py` | Task 1 engine runs; hit rates and reuse patterns |
| `mix.py` | the two mixed traces |
| `offline.py` | offline cache simulator and the 12 policies we compare |
| `task2_offline.py` | all 12 policies × all traces × both cache sizes |
| `run_task2.py` | the finalists on the engine, compared with offline |
| `adaptivity.py` | stress test: held-out samples × API share × start rate × think time × cache size; also re-checks Milestone 2's timing |
| `run_adaptivity.py` | 12 of those environments on the engine, with the offline prediction next to each |
| `points.py` | prints every gain in this README, in points, from the committed CSVs |
| `tests/core/block/test_workload_evictor.py` | 29 tests: tag parsing, each policy's eviction order, LeCaR3's and LeCaR's learning and ghost lists, tags through the scheduler and the real allocator |

Things to note:
- **The tag depends on request IDs.** IDs must start with `chat-`, `agent-` or
  `api-`. vLLM turns `X-Request-Id: api-5-0` into `cmpl-api-5-0-0`, and
  `set_cache_owner` strips `cmpl-` and keeps the first word.
- **Engine runs are real time.** Run them one at a time; parallel runs compete
  for CPU and shift the timing.
- **Results:** raw runs go to the gitignored `runs/`; small tables and figures
  are committed in `m3-results/` (CSVs force-added, since `*.csv` is ignored).
- **Adding a policy:** add it to `offline.py` (a rank function in `RANKS`, or
  a class in `make_policy`) and to `task2_offline.py`'s list. If it looks
  good, add it to `WorkloadEvictor` and `run_task2.py`.

Inputs go in `data/`: ShareGPT (as in Milestone 2); `data/agentbank/` with
`alfworld.parquet`, `webshop.parquet`, `intercode_bash.parquet` from
[AgentBank](https://huggingface.co/datasets/Solaris99/AgentBank);
`data/bailian/qwen_traceB_blksz_16.jsonl` from
[qwen-bailian-usagetraces-anon](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon).

```bash
mkdir -p data/agentbank data/bailian
for t in alfworld webshop intercode_bash; do
  curl -fL -o data/agentbank/$t.parquet \
    https://huggingface.co/datasets/Solaris99/AgentBank/resolve/main/$t/train-00000-of-00001.parquet
done
curl -fL -o data/bailian/qwen_traceB_blksz_16.jsonl \
  https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main/qwen_traceB_blksz_16.jsonl
python milestone3/prepare_task1.py data/ShareGPT_V3_unfiltered_cleaned_split.json \
  data/agentbank data/bailian/qwen_traceB_blksz_16.jsonl runs/m3-task1
python milestone3/run_task1.py runs/m3-task1          # 18 engine runs, ~1 h
python milestone3/analyze_task1.py runs/m3-task1
python milestone3/mix.py runs/m3-task1 runs/m3-task2
python milestone3/task2_offline.py runs/m3-task1 runs/m3-task2   # offline, ~25 s
python milestone3/run_task2.py runs/m3-task2           # 24 engine runs, ~90 min
python milestone3/adaptivity.py data/ShareGPT_V3_unfiltered_cleaned_split.json \
  data/agentbank data/bailian/qwen_traceB_blksz_16.jsonl runs/m3-adaptivity   # offline, ~15 min
python milestone3/run_adaptivity.py data/ShareGPT_V3_unfiltered_cleaned_split.json \
  data/agentbank data/bailian/qwen_traceB_blksz_16.jsonl runs/m3-adaptivity-engine   # 60 engine runs, ~4.5 h
```
