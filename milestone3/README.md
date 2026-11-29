# Milestone 3: cache eviction for mixed workloads

Builds on [Milestone 1](../milestone1/README.md) (simulator inside vLLM) and
[Milestone 2](../milestone2/README.md) (chatbot replay, hit metric, FIFO/LFU).
Results: [m3-results/](../m3-results/README.md). How to run: [section 13](#13-run-it).

## 1. Problem

The spec, verbatim:

- **Task 1:** "First, experiment with different cache eviction policies across
  the various workloads and determine which policy performs best for each
  workload." ("you may fix the prefix cache size and block size while varying
  only the eviction policy.")
- **Task 2:** "please design an eviction policy that performs best under a
  mixed workload." "Please compare the effectiveness of your designed eviction
  policy against the baselines (e.g., LRU and LFE for all requests.)" (we read
  "LFE" as LFU). Things to consider:
  - "What is the difference in their KV cache reusing time interval?"
  - "What is the difference in their KV cache reusing portion?"
  - "How do I know a request belongs to which workload type?"

In short: different kinds of traffic reuse the cache differently. Find the
best eviction policy for each, then one policy for all of them mixed together.

## 2. Metrics

Same as Milestone 2. The cache is made of 16-token **blocks**; a block only
matches if everything before it matches too. A request's **hits** are the
leading blocks of its prompt that are already cached (counted once, when the
request is first scheduled).

| Metric | Definition | Answers |
| --- | --- | --- |
| **Hit fraction** (main metric) | hit blocks × 16 ÷ prompt tokens, averaged over requests | how much prefill is skipped |
| Share of blocks reused | blocks hit at least once ÷ all blocks created | "reusing portion" |
| Hits per reused block | mean hits among blocks hit at least once | how hot the reused blocks are |
| Reuse gap (median, P90) | time between two uses of the same cached block | "reusing time interval" |

On a mixed trace we report the hit fraction overall and per workload.

## 3. Input

### Three workloads (`prepare_task1.py`)

| Workload | Source (from the spec's list) | What a request is | Requests |
| --- | --- | --- | --- |
| **chat** | ShareGPT, Milestone 2's 100 conversations | one turn of a conversation; prompt = all earlier turns | 355 |
| **agent** | [AgentBank](https://huggingface.co/datasets/Solaris99/AgentBank): alfworld, webshop, intercode_bash, 100 trajectories | one agent step; prompt = task + all earlier steps and observations | 671 |
| **api** | [Qwen-Bailian](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon) trace B, first 120 s | one independent API call | 3,066 |

**Cleaning:**
- **chat and agent:** AgentBank uses ShareGPT's `{"from", "value"}` format, so
  both go through Milestone 2's cleaning unchanged: user/assistant roles only,
  turns must alternate, the Qwen chat template builds each prompt, and a
  conversation stops at the context limit.
- **api:** Bailian has no text, only one hash per 16-token block. Each hash
  becomes 16 synthetic token IDs (2 encode the hash, 14 are filler), so
  requests with the same hashes get the same prompt and share cache exactly as
  in the real trace. Requests longer than the context, and empty ones, are dropped.

**Timing:**
- chat and agent have no timestamps: new conversations start at 2/s and a user
  (or the environment) replies 5 s after each answer on average (both Poisson,
  as in Milestone 2).
- api uses the trace's own timestamps (spec: "Some traces have the request
  sending time. If so, the client simulator can directly use it.").

### Mixing them (`mix.py`)

All three on one timeline starting at 0; each conversation keeps its own timing.

| Mix | chat | agent | api | Why |
| --- | --- | --- | --- | --- |
| `mix_full` | 355 (9%) | 671 (16%) | 3,066 (75%) | everything; API dominates |
| `mix_balanced` | 355 (20%) | 671 (37%) | 767 (43%) | every 4th API request, so no workload dominates |

**Why two mixes.** API has 3× as many requests as chat and agent combined.
In `mix_full` it fills most of the cache and dominates the overall hit
fraction (each request counts once), so a policy that suits API can win the
mix for that reason alone. That is what happens with LFU at 1,365 blocks.
`mix_balanced` gives the three workloads similar request counts, so all
three matter.

**How `mix_balanced` thins API.**
- **Method:** it keeps every 4th row (`[::4]`), with timestamps unchanged.
  This is deterministic and even across the 120 s, and cuts API's rate by 4×
  without changing the shape of its traffic. Squeezing or stretching the times
  instead would change the reuse gaps we measure.
- **Why not a shorter window:** we could balance the counts by taking only
  the first 40 s of API (992 requests). But chat and agent requests run from
  0 to 160 s and 0 to 204 s, and more than half arrive after 40 s, so they
  would mostly run alone. Thinning the 120 s window keeps API running
  alongside 90–97% of chat and agent requests, so the workloads actually
  compete for the cache.
- **Side effect:** thinning also changes API as a workload. Fewer requests
  share each prefix, so even with an unlimited cache, API's hit fraction drops
  from 0.535 to 0.472 (offline). At our cache sizes the effect is small,
  because thinning also lowers the pressure. API alone with LRU goes from
  0.334 → 0.324 at 1,365 blocks and 0.433 → 0.430 at 5,461 blocks. So
  API's lower hit fraction inside `mix_balanced` (0.297 at 1,365 blocks)
  comes mostly from competing with chat and agent, not from thinning.
- **Thinning by conversation isn't needed:** there are no follow-up turns to
  keep together (`parent_chat_id` is -1 for every row in the window). All of
  API's reuse is between separate calls, such as a shared prompt.

**Timing overlap.** chat and agent conversations start at 2/s, so all 100 of
each start within the first ~50 s (last first turn at 52 s and 48 s), and
their follow-ups continue after that. API is spread over the full 120 s. The
workloads therefore overlap most at the start of the mix.

### Assumptions about the environment

| Assumption | Value |
| --- | --- |
| Model | Qwen2.5-0.5B-Instruct (its KV size sets blocks per GiB) |
| Context | 8,192 tokens |
| Block size | 16 tokens (fixed, as the spec allows) |
| Cache size | 0.25 GiB = **1,365 blocks** (tight) and 1 GiB = **5,461 blocks** (roomy). Milestone 2's 8 GiB never fills, so no policy would matter |
| Compute time | none; the simulator answers in ~0.06 s |
| Workload tag | **yes**: every request ID starts with its workload (`chat-…`, `agent-…`, `api-…`) and the cache can read it ([section 7](#7-task-1-results-and-the-specs-three-questions)) |

## 4. Why simulators, and how they work

We use two, for different jobs:

1. **The engine simulator (Milestone 1)**: real vLLM with the GPU model
   replaced by a trace lookup. Everything that decides cache hits (scheduler,
   block manager, prefix cache, evictor) is real vLLM code. Every result we
   report comes from here. It runs in real time, though: one case takes
   2–5 minutes, and Task 2 alone is 20 runs (~75 min).
2. **The offline simulator (`offline.py`)**: a small Python copy of vLLM's
   prefix cache that replays a trace in about a second. It lets us try 20+
   policy ideas cheaply; only the best ones get implemented in vLLM.

How the offline simulator works: it walks through requests in time order. For
each request it hashes the prompt into blocks exactly like vLLM, counts the
leading cached blocks as hits, and adds the missing blocks, evicting free
blocks with the policy when the cache is full. When the request finishes, its
blocks (prompt and response) become free and evictable. It is trusted only
because it matches the engine ([section 11](#11-how-we-know-the-findings-are-valid)).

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

| File | Change | Why it is needed |
| --- | --- | --- |
| `core/block/common.py` | `set_cache_owner(request_id)` remembers the current request's workload | The evictor only sees block IDs, never the request, so it can't otherwise know a block's workload |
| `core/block_manager.py`, `core/scheduler.py` | One call each, before allocating (prefill) and appending (decode) | These are the two places new blocks are created |
| `core/evictor.py` | `WorkloadEvictor`: the three policies | vLLM has only LRU (plus our FIFO/LFU) |
| `core/block/prefix_caching_block.py` | Pass the block's hash to `admit()` | LeCaR3 remembers evicted blocks by hash (block IDs get reused, hashes don't) |

**Why it's minimal:** about 140 lines, nearly all inside `WorkloadEvictor`.
The default path is untouched: vLLM's `LRUEvictor` is still used unless
`VLLM_PREFIX_EVICTION_POLICY=ONESHOT|FASTAGE|LECAR3` is set. The tag is a
global set right before allocation instead of a new argument threaded through
vLLM's allocator API.

## 6. Baselines and upper bound

| Policy | Evicts | Role |
| --- | --- | --- |
| **LRU** | the free block used least recently (vLLM's default) | baseline |
| **FIFO** | the free block cached earliest | baseline |
| **LFU** | the free block with the fewest hits | baseline (the spec's "LFE") |
| **LeCaR** | LRU's or LFU's choice, picked by learned weights (no tags) | learned baseline, see [section 8](#8-from-task-1-to-task-2-our-policies) |
| **Belady** | the free block whose next use is furthest in the future | upper bound, offline only |

All of them break ties by evicting the deepest block first, as vLLM's LRU does.

Belady needs the future, so no real system can run it; it shows how much
room is left. It is a *greedy* oracle: classic Belady is optimal for
counting single-block hits, but here a block only counts if all blocks before
it hit too, so it is a strong reference point rather than a proven optimum.

## 7. Task 1 results, and the spec's three questions

**Hit fraction per workload (engine):**

| Workload | 0.25 GiB: LRU / FIFO / LFU | 1 GiB: LRU / FIFO / LFU | Best |
| --- | --- | --- | --- |
| chat | **0.519** / 0.495 / 0.419 | **0.726** / 0.707 / 0.700 | LRU |
| agent | **0.705** / 0.632 / 0.479 | 0.779 / 0.779 / 0.779 (cache never fills) | LRU |
| api | 0.332 / 0.293 / **0.423** | 0.432 / 0.392 / **0.489** | LFU |

**Reuse pattern per workload** (1 GiB, LRU, the fewest evictions):

| Workload | Median reuse gap | P90 reuse gap | Share of blocks reused | Hits per reused block |
| --- | --- | --- | --- | --- |
| chat | 4.5 s | 12.4 s | 58% | 2.8 |
| agent | 3.2 s | 10.6 s | 84% | 4.8 |
| api | **0.16 s** | 2.7 s | **4%** | **18.5** |

**The spec's three questions:**

1. *"What is the difference in their KV cache reusing time interval?"*
   chat and agent reuse a block after one think time (median 3–5 s): the next
   turn needs the history. API reuse is either almost immediate (median
   0.16 s, other callers sending the same prefix) or never.
2. *"What is the difference in their KV cache reusing portion?"* chat and
   agent reuse most blocks (58%, 84%) a few times each. API reuses only 4% of
   its blocks, but those few are very hot (18.5 hits each): shared system
   prompts and templates. 96% of API blocks are used once and never again.
3. *"How do I know a request belongs to which workload type?"* In our
   experiments, from the request ID prefix our replay client sets
   (`chat-…`, `agent-…`, `api-…`). A real server would use something it
   already has: the API key or tenant, the endpoint or product the request
   came from, or a header set by the client. Without any tag, a policy must
   learn from behavior instead (LeCaR does this; see section 9).

**Meaning:** chat and agent reuse their *own recent* history, so **recency**
predicts reuse (LRU wins). API traffic shares a *few hot* prefixes and uses
everything else once, so **frequency** predicts reuse (LFU wins). LFU is bad
for chat and agent because a turn's newest blocks have 0 hits yet are exactly
what the next turn needs.

## 8. From Task 1 to Task 2: our policies

The problem on the mix: LRU treats a fresh single-use API block (useless 96%
of the time) the same as fresh chat history (needed in ~4 s). The API blocks
arrive 10× faster, so they push the chat and agent history out. LFU fixes API
but throws away fresh history. So we keep LRU's recency but treat
**API blocks that were never reused** as the first to go. Each policy changes
one thing from the previous one:

| Policy | Rule | Why this way |
| --- | --- | --- |
| **OneShotAPIFirst** | Evict free API blocks with 0 hits first (oldest first); otherwise LRU | Task 1: an API block that hasn't been reused almost never will be. Hot API prefixes have hits, so they are protected |
| **FastAge32** | Same, but such blocks only *age 32× faster* than others: one is evicted once 32 × its idle time exceeds the idle time of the oldest other free block | Some API blocks get their first reuse within ~0.16 s, so they deserve a short grace period. Scaling with the cache's oldest idle time makes the grace long when the cache is roomy and short when it is tight. 32 ≈ chat's reuse gap ÷ API's (4.5 s ÷ 0.16 s) |
| **LeCaR3** | At each eviction, follow one of three experts (LRU, LFU, OneShotAPIFirst), picked at random by weight. Each expert remembers the blocks it evicted (a "ghost list"); when one of them is needed again, that expert's weight drops | No fixed rule wins everywhere (LFU still wins with a small cache and mostly API). Let the cache learn which rule fits right now. Based on LeCaR (HotStorage '18), with the paper's learning rate 0.45 and discount 0.005^(1/cache size) |

LeCaR3 uses the tag only through its OneShotAPIFirst expert. Plain **LeCaR**
(LRU + LFU only, no tags) is our learned baseline: it tells us whether the tag
adds anything.

We also compared the two halves of OneShotAPIFirst, FastAge with k = 8 and 128, and plain LeCaR; we tried 11 other ideas and dropped them ([m3-results](../m3-results/README.md)). The lessons that shaped the finalists:

- Hit count alone (protect blocks that were hit) evicts fresh chat history,
  and the tag alone (evict all API first) loses API's hot prefixes. Together
  (OneShotAPIFirst) they work.
- A fixed grace period (keep new API blocks τ seconds) collapses in a small
  cache (full mix, 1,365 blocks: 0.348 → 0.201 at τ = 2 s). FastAge fixes that
  by scaling with cache pressure.
- Learned reuse odds per class fail unless they also use reuse speed: a
  just-freed chat block and an old one look the same otherwise.

## 9. Task 2 results

**Engine, mean hit fraction:**

| Mix, blocks | LRU | LFU | OneShotAPIFirst | FastAge32 | LeCaR3 | LeCaR3 vs LRU | Belady (offline) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| balanced, 1365 | 0.331 | 0.340 | 0.376 | 0.381 | **0.394** | +19% | 0.537 |
| balanced, 5461 | 0.550 | 0.471 | 0.553 | 0.568 | **0.579** | +5% | 0.638 |
| full, 1365 | 0.304 | **0.368** | 0.343 | 0.339 | 0.346 | +14% | 0.465 |
| full, 5461 | 0.433 | 0.471 | 0.483 | 0.498 | **0.508** | +17% | 0.581 |

**Tags or no tags (offline):**

| Mix, blocks | LeCaR (no tags) | LeCaR3 (with tag) |
| --- | --- | --- |
| balanced, 1365 | 0.379 | **0.399** |
| balanced, 5461 | **0.575** | 0.574 |
| full, 1365 | 0.347 | 0.348 |
| full, 5461 | 0.483 | **0.502** |

**What it means:**
- **Our policies beat vLLM's default LRU in every case** (+5% to +19% for
  LeCaR3), and LeCaR3 is best in 3 of 4.
- **Who gains:** chat and agent. Full mix, 5,461 blocks, LRU → LeCaR3 on the
  engine: chat 0.404 → 0.587, agent 0.525 → 0.716, and API doesn't lose
  (0.417 → 0.454).
- **LFU still wins with a small cache and mostly API traffic** (full, 1,365).
  There, keeping API's hot prefixes matters most, and the mean is dominated by
  API requests (75% of the mix).
- **The tag helps only sometimes.** Plain LeCaR is within 0.002 of LeCaR3 in
  2 of 4 cases. Most of the gain comes from learning between LRU and LFU, and
  the tag adds about 0.02 when chat and agent history is under pressure.
- **Room is left:** Belady is 0.06–0.14 higher.
- **The size of the gain depends heavily on the conditions.** +5–19% holds
  for our tight caches. With a roomy cache (16,384 blocks) the average gain
  over LRU is only +1.5%, and it shrinks further with fast agents or a
  token-weighted metric.

## 10. Interesting phenomena

- **Noisy neighbors.** Chat alone at 1 GiB with LRU: 0.726. Chat inside the
  full mix, same cache and policy: 0.404. The workload didn't change; API's single-use blocks
  evicted its history.
- **Agent at 1 GiB never evicts** (all policies 0.779): 100 agent trajectories
  fit in 5,461 blocks.
- **LFU's opposite effects.** It is the worst policy for agent (0.479 vs LRU
  0.705 at 0.25 GiB) and the best for API: same rule, opposite reuse patterns.
- **Protecting reused blocks backfires** on chat (0.382 vs LRU 0.527 alone at
  1,365 blocks): the block that matters next is the one with 0 hits.
- **A learner without tags nearly matches hand-written rules.** LeCaR gets
  close to OneShotAPIFirst without knowing any workload, and it raises chat
  and agent without lowering API (full, 5,461: API 0.451 vs LRU 0.417).
- **Mean hit fraction counts requests, not traffic types.** In `mix_full`, API
  is 75% of requests, so a policy that helps chat a lot moves the overall
  number only a little. That is why we also report per-workload numbers and
  the balanced mix.

## 11. How we know the findings are valid

| Check | Result |
| --- | --- |
| Offline simulator vs engine, all 18 Task 1 cases (3 workloads × LRU/FIFO/LFU × 2 sizes) | every mean hit fraction within 0.008 (engine run-to-run noise ≈ 0.003) |
| Engine LFU evicts the right block | logged every eviction: 3,987 of 3,987 chose the deepest of the least-hit free blocks |
| New vLLM evictors vs offline | 20 engine runs, all within 0.014 of offline, same ranking |
| LeCaR3 randomness | 5 seeds vary by at most 0.009 |
| Upper bound | every policy's overall hit fraction is below Belady's in every case (offline) |
| vLLM's own block tests after our changes | 378 passed |
| `tests/core/block/test_workload_evictor.py` (24 tests): workload tag parsing; ONESHOT order (API never hit first, reused API is LRU, deepest on ties); FASTAGE's 32× rule and fallbacks; LECAR3 follows the chosen expert, penalizes an expert whose eviction comes back, keeps ghost lists about cache size; tags set by the scheduler; eviction and ghost hashes through the real allocator | 24 passed (with `tests/simulator` and the prefix-cache tests: 312 passed) |

**Limitations:**
- **One sample.** Each workload is one sample (seed 42, the first 120 s of the
  Bailian trace) and two mix ratios.
- **Design and test cases overlap.** We designed the policies on the same four
  cases we report (FastAge's k = 32 was picked from 8/32/128 there), so the
  gains could be partly overfit. LeCaR's learning rate and discount come from
  the paper, not from tuning.
### Held-out test (`robustness.py`, `m3-results/robustness/`)

To check for overfitting, we froze the finalists (no parameter changes) and
replayed them offline on data never used in design:
- 5 new samples: seeds 1–5 for chat and agent (different conversations and
  timing), each with a different Bailian window (starting at 1,200 s,
  2,400 s, …, 6,000 s);
- API share of requests 0 / 25 / 50 / 75%;
- 3 cache sizes, including 2,730 blocks, which was never used in design.

Gain of LeCaR3 over LRU (mean ± std over the 5 samples; samples where it beats
the best of LRU/FIFO/LFU in brackets):

| API share | 1,365 blocks | 2,730 blocks | 5,461 blocks |
| --- | --- | --- | --- |
| 0% | +6.1 ± 2.3% (5/5) | +3.1 ± 0.7% (5/5) | +0.2 ± 0.2% (4/5) |
| 25% | +15.6 ± 3.3% (5/5) | +9.9 ± 2.0% (5/5) | +2.6 ± 1.8% (5/5) |
| 50% | +21.2 ± 3.5% (5/5) | +18.3 ± 2.5% (5/5) | +9.8 ± 2.7% (5/5) |
| 75% | +22.1 ± 6.5% (**0/5**, LFU wins) | +21.6 ± 3.7% (3/5) | +17.4 ± 2.6% (5/5) |

![held-out results](../m3-results/robustness/robustness.png)

What it shows:
- **The gains hold on new data.** LeCaR3 beats LRU in all 45 sample ×
  condition pairs with API traffic, and its mean gain is a similar size to
  the original cases.
- **The one known weak spot repeats too.** With a tight cache and mostly API
  traffic, LFU is best (LeCaR3 is 9.6% below it). With 2,730 blocks and 75%
  API, LeCaR3, OneShotAPIFirst and FastAge32 roughly tie with LFU (+1.5 to
  +2.8%).
- **The tag helps when there is API traffic.** LeCaR3 ≥ LeCaR at every API
  share above 0 except 25% at 5,461 blocks (a tie). With no API traffic, plain
  LeCaR is slightly better (its third expert just duplicates LRU there).
- **The gain grows with the API share and shrinks with cache size**: a roomy
  cache has less to evict, so the policy matters less.
- **Belady stays far above** (+2% to +80% over LRU), so there is still room.
- **Engine spot check** (seed 1, 50% API, 2,730 blocks): engine vs offline
  LRU 0.366 / 0.367, LFU 0.349 / 0.346, FastAge32 0.429 / 0.429, LeCaR3
  0.443 / 0.442. All within 0.003, same ranking; LeCaR3 is +21% over LRU on
  the engine. The other held-out cases are offline only.

### Sensitivity to sending times (`timing.py`, `m3-results/timing/`)

chat and agent have no timestamps, so their sending times are our assumption
(5 s mean think time for both). For an agent, the "think time" is how long
the environment takes to answer, which is probably much shorter. We replayed
the same samples offline with faster agents (API keeps its real timestamps):

| Mix, blocks | Agent 5 s (ours): LRU → LeCaR3 | Agent 0.5 s | Agent 0.1 s |
| --- | --- | --- | --- |
| balanced, 1,365 | 0.334 → 0.399 (+19%) | 0.461 → 0.488 (+6%) | 0.479 → 0.497 (+4%) |
| balanced, 5,461 | 0.550 → 0.574 (+4%) | 0.582 → 0.588 (+1%) | 0.584 → 0.592 (+1%) |
| full, 1,365 | 0.304 → 0.348 (+14%) | 0.355 → 0.404 (+14%) | 0.382 → 0.409 (+7%) |
| full, 5,461 | 0.434 → 0.502 (+16%) | 0.477 → 0.518 (+9%) | 0.477 → 0.514 (+8%) |

- **Task 1 doesn't change:** agent alone prefers LRU at every think time.
- **Task 2's gains shrink with fast agents.** Agent history is reused before
  it can be evicted, so it competes less with API; what remains is mostly
  chat against API.
- **Fixed rules can lose to LRU; the learned ones don't.** With a roomy cache
  and fast agents (balanced, 5,461 blocks), OneShotAPIFirst falls below LRU
  (0.566 vs 0.582), and FastAge32 does too at 0.5 s (0.576). With fast agents,
  LeCaR3 is within 0.005 of the best policy in every case.
- **LFU's win at full, 1,365 disappears with fast agents.** FastAge32 0.405
  vs LFU 0.395 at 0.5 s; 0.412 vs 0.410 at 0.1 s.
- **So:** the rankings in Task 1 and Milestone 2 don't depend on our timing
  assumption, but how much Task 2 gains does. Our 5 s agent setting is the
  most favorable case for the tag-based rules; LeCaR3 is the robust choice.

### When does LeCaR3 help? (`adaptivity.py`, `m3-results/adaptivity/`)

LeCaR3 (frozen) vs LRU, FIFO and LFU, offline, on 3 held-out samples, over
108 environments: API share 0/25/50/75% × chat and agent start rate 1/2/4
new conversations per second × think time 1/5/20 s × cache 1,365 / 5,461 /
16,384 blocks. (Scaling all times by one factor barely changes eviction
order, so start rate and think time are varied separately.)

| Cache | LeCaR3 vs LRU: mean (range) | vs best of LRU/FIFO/LFU: mean (worst) |
| --- | --- | --- |
| 1,365 blocks | +11.1% (−0.0 to +20.8%) | +4.9% (−9.1%) |
| 5,461 blocks | +6.4% (−1.0 to +17.1%) | +4.8% (−1.0%) |
| 16,384 blocks | +1.5% (−0.3 to +10.0%) | +1.2% (−0.3%) |

![LeCaR3 vs best baseline](../m3-results/adaptivity/adaptivity.png)

- **It adapts; it never collapses.** LeCaR3 is at least as good as LRU in 100
  of 108 environments, and is never more than 1.0% worse. It is within 1% of
  the best baseline in 102 of 108.
- **How much it gains depends on the environment:**
  - **Cache pressure matters most.** The average gain falls from +11% to
    +1.5% as the cache grows. When little needs evicting, every policy looks
    alike.
  - **More API traffic, more gain over LRU** (+1.8% at 0% API to +10.8% at
    75%), because there are more single-use API blocks to evict first.
  - **Longer think times help LeCaR3** (+3.5% at 1 s, about +7.8% at 5–20 s),
    because history waits longer and is easier for LRU to lose.
  - **The start rate barely matters** (+6.0 to +6.5% at 1–4/s).
- **The one weak spot:** a tight cache with 75% API traffic and think times
  of 5 s or more. There LFU wins by 3.7–9.1%. LeCaR3 learns to lean towards
  LFU, but not fully.
- **Why another attempt saw about +2%:** a teammate's policy (WARD, on
  `origin/m3-new-attempt`) gained +2.0% token-weighted. That was with a
  262,144-token cache (16,384 blocks), 1 s agent delays and a mix that
  includes long coding prompts LRU already serves well. With her cache size,
  agent timing and metric, LeCaR3 gains +0–1.5% on our mixes. So the
  difference comes mostly from the setup, not the policy.

## 12. Our code, and things to note

```
prepare_task1.py → workload traces → run_task1.py / analyze_task1.py   (Task 1, engine)
                 → mix.py → mixed traces → task2_offline.py             (Task 2, offline, ~40 s)
                                         → run_task2.py                 (Task 2, engine, ~75 min)
```

| File | Role |
| --- | --- |
| `prepare_task1.py` | Build the chat, agent and api traces |
| `run_task1.py`, `analyze_task1.py` | Task 1 engine runs; hit rates and reuse patterns |
| `mix.py` | The two mixed traces |
| `offline.py` | Offline cache simulator and the 12 policies we compare |
| `task2_offline.py` | All policies × all traces × both cache sizes |
| `run_task2.py` | The finalists on the engine, compared with offline |
| `robustness.py` | The frozen finalists on held-out samples, API shares and cache sizes |
| `timing.py` | The same samples with other sending times (M2 chat, M3 agent) |
| `adaptivity.py` | LeCaR3 vs baselines over API share × start rate × think time × cache size |

Things to note:
- **The tag depends on request IDs.** IDs must start with `chat-`, `agent-` or
  `api-`. vLLM turns `X-Request-Id: api-5-0` into `cmpl-api-5-0-0`, and
  `set_cache_owner` strips `cmpl-` and keeps the first word.
- **Engine runs are real time.** Run them one at a time; parallel runs compete
  for CPU and shift the timing.
- **Results:** raw runs go to the gitignored `runs/`. Small final tables and
  plots are committed in `m3-results/` (the CSVs are force-added because `*.csv`
  is gitignored).
- **Adding a policy:** add it to `offline.py` (a rank function in `RANKS`, or
  a class in `make_policy`) and to `task2_offline.py`'s list. If it looks
  good, add it to `WorkloadEvictor` and `run_task2.py`.

## 13. Run it

Inputs go in `data/`:
- ShareGPT, as in Milestone 2.
- `data/agentbank/` with `alfworld.parquet`, `webshop.parquet` and
  `intercode_bash.parquet` from
  [AgentBank](https://huggingface.co/datasets/Solaris99/AgentBank).
- `data/bailian/qwen_traceB_blksz_16.jsonl` from
  [qwen-bailian-usagetraces-anon](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon).

```bash
python milestone3/prepare_task1.py data/ShareGPT_V3_unfiltered_cleaned_split.json \
  data/agentbank data/bailian/qwen_traceB_blksz_16.jsonl runs/m3-task1
python milestone3/run_task1.py runs/m3-task1          # 18 engine runs, ~1 h
python milestone3/analyze_task1.py runs/m3-task1
python milestone3/mix.py runs/m3-task1 runs/m3-task2
python milestone3/task2_offline.py runs/m3-task1 runs/m3-task2   # all policies offline, ~40 s
python milestone3/run_task2.py runs/m3-task2           # 20 engine runs, ~75 min
python milestone3/robustness.py data/ShareGPT_V3_unfiltered_cleaned_split.json \
  data/agentbank data/bailian/qwen_traceB_blksz_16.jsonl runs/m3-robustness   # offline, a few minutes
python milestone3/timing.py data/ShareGPT_V3_unfiltered_cleaned_split.json \
  data/agentbank runs/m3-task1                         # offline, a few minutes
python milestone3/adaptivity.py data/ShareGPT_V3_unfiltered_cleaned_split.json \
  data/agentbank data/bailian/qwen_traceB_blksz_16.jsonl runs/m3-adaptivity   # offline, ~15 min
```
