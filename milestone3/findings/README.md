# Milestone 3 findings

Small, final results only. Raw runs stay in the gitignored `m3-results-task1/`
and `m3-results-task2/` folders.

## Task 1: best policy per workload (engine runs)

`task1/summary.csv`, `task1/reuse_by_workload.csv`, `task1/task1_policies.png`.
Chat and agent prefer LRU; the Bailian API trace prefers LFU. Chat and agent
reuse their own recent history; API requests share a few hot prefixes, and 96%
of their blocks are never reused.

## Task 2: policies on the mixed traces (offline simulator)

`task2/results.csv`, `task2/policies.png`. Mean fraction of prompt prefill
skipped. The offline simulator matches the engine within 0.008 on all Task 1
cases. Each candidate changes one thing relative to LRU (ties go to the
deepest block):

| Policy | Evicts first | Uses |
| --- | --- | --- |
| ProtectReused | blocks never hit, then LRU | hit count |
| APIFirst | all API blocks, then LRU | workload tag |
| OneShotAPIFirst | API blocks never hit, then LRU | tag + hit count |
| ClassOdds | the class (workload × hit yet?) least likely to be reused, LRU inside | learned reuse odds per class |
| ClassOddsTiming | the class whose oldest block has the fewest expected reuses per second | learned odds + reuse speed per class |
| LeCaR | the LRU or LFU candidate, picked by learned weights | ghost-list regret, no tags |
| Belady | block used furthest in the future | the future (upper bound) |

The three learned policies learn online from ghost lists (recently evicted
hashes, as many as the cache holds). LeCaR uses the paper's settings (learning
rate 0.45, discount 0.005^(1/N)); over 5 seeds its results vary by at most 0.009.

| Mix, blocks | LRU | LFU | OneShotAPIFirst | ClassOdds | ClassOddsTiming | LeCaR | Belady |
| --- | --- | --- | --- | --- | --- | --- | --- |
| balanced, 1365 | 0.334 | 0.337 | **0.382** | 0.307 | 0.379 | 0.379 | 0.537 |
| balanced, 5461 | 0.549 | 0.472 | 0.558 | 0.518 | 0.551 | **0.575** | 0.638 |
| full, 1365 | 0.304 | **0.367** | 0.348 | 0.364 | 0.329 | 0.347 | 0.465 |
| full, 5461 | 0.434 | 0.457 | **0.484** | 0.461 | 0.463 | 0.483 | 0.581 |

ProtectReused (0.325 / 0.468 / 0.361 / 0.452) and APIFirst (0.329 / 0.502 /
0.273 / 0.382) are in `task2/results.csv`.

What each aspect does:

- **Hit count alone (ProtectReused) doesn't help.** A chat or agent turn's newest
  blocks have 0 hits but are needed by the next turn, so protecting hit blocks
  evicts exactly them (chat alone at 1365 blocks: 0.382 vs LRU 0.527).
- **The workload tag alone (APIFirst) moves the problem.** Chat and agent gain a
  lot (full mix, 5461: chat 0.404 → 0.695), but API loses its hot prefixes
  (0.417 → 0.263).
- **Tag + hit count (OneShotAPIFirst) keeps most of both.** Only API blocks that
  were never reused go first. Best or tied in 3 of 4 cases.
- **Learned odds without timing (ClassOdds) fail for the same reason as
  ProtectReused.** A chat block that was just freed is likely to be reused, an
  old one isn't; odds per class can't tell them apart (chat alone at 1365
  blocks: 0.438 vs LRU 0.527).
- **Adding reuse speed (ClassOddsTiming) fixes that** (chat alone: 0.519) and
  rediscovers the hand rule's gains on the mixes, but doesn't beat it.
- **LeCaR matches the hand rule without any workload tags** (best at balanced
  5461, within 0.005 elsewhere except full 1365), and it is the only policy
  that doesn't trade API's hit rate for chat's (full mix, 5461: API 0.451 vs
  OneShotAPIFirst 0.404).
- **When the cache is small and API traffic dominates (full, 1365), plain LFU
  still wins**: there, keeping hot API prefixes matters most.
- **Headroom remains.** Belady is 0.06–0.12 above the best policy.

### Round 3: ideas aimed at the remaining gap

Where OneShotAPIFirst loses (full mix, 5461 blocks): 23,130 of 24,709 evicted
blocks that were needed again are API blocks never reused yet, and 15,773 of
those had been idle under 0.5 s. With the small balanced cache, the losses are
chat and agent history idle under 10 s (about one think time): not enough room.

| Policy | Idea | Uses |
| --- | --- | --- |
| Grace0.5 / 1 / 2 | OneShotAPIFirst, but a never-reused API block goes first only after τ s idle | tag, hits, idle time |
| NormalizedIdle | evict the block idle for the most "typical reuse gaps" of its workload (chat 4.5 s, agent 3.2 s, API 0.16 s, from Task 1) | tag + Task 1 gaps |
| SharedFirst | protect blocks reused by another conversation; LRU otherwise | conversation ID |
| EqualQuota | each workload gets a third of the cache; evict from the one most over its share | tag |
| ARC | classic: not-yet-reused vs reused lists, target size learned from ghost lists | nothing |
| LeCaR3 | LeCaR with three experts: LRU, LFU, OneShotAPIFirst | tag (via the third expert) |

| Mix, blocks | OneShotAPIFirst | LeCaR | Grace0.5 | Grace2 | NormalizedIdle | SharedFirst | EqualQuota | ARC | LeCaR3 | Belady |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| balanced, 1365 | 0.382 | 0.379 | 0.380 | 0.337 | 0.338 | 0.345 | 0.358 | 0.315 | **0.399** | 0.537 |
| balanced, 5461 | 0.558 | **0.575** | 0.564 | 0.573 | 0.541 | 0.551 | 0.548 | 0.544 | 0.574 | 0.638 |
| full, 1365 | 0.348 | 0.347 | 0.318 | 0.201 | 0.289 | 0.361 | 0.302 | 0.343 | 0.348 | 0.465 |
| full, 5461 | 0.484 | 0.483 | 0.497 | 0.484 | 0.439 | 0.465 | 0.447 | 0.473 | **0.502** | 0.581 |

(LFU is still best at full, 1365: 0.367.)

- **A grace period helps only when there is room for it.** With the large cache,
  Grace raises the full mix from 0.484 to 0.497 (τ = 0.5 s) and the balanced mix
  from 0.558 to 0.573 (τ = 2 s). With the small cache, keeping new API blocks
  around pushes chat and agent history out instead (full, 1365: 0.348 → 0.201
  at τ = 2 s). The right τ depends on cache pressure.
- **One typical gap per workload (NormalizedIdle) is too coarse.** It keeps chat
  and agent well, but API's 0.16 s gap makes even hot API prefixes look stale
  after a short pause, so API drops (full, 5461: 0.344 vs LRU 0.417).
- **Protecting prefixes shared across conversations (SharedFirst) helps API**
  (best API hit rates, close to LFU overall at full, 1365) **but not chat**,
  whose value is in its own history.
- **Static equal shares (EqualQuota) and ARC don't beat LRU-based rules.**
- **Learning over the hand rule works best: LeCaR3** is best or within 0.001 of
  the best in 3 of 4 cases, and clearly above both LeCaR and OneShotAPIFirst in
  2 of them (balanced 1365, full 5461). It learns when to follow the hand rule
  and when to fall back to LRU or LFU.

### Round 4: a grace period that adapts to cache pressure (FastAge)

FastAge(k): API blocks that were never reused age k times faster than other
blocks. Such a block is evicted once k × its idle time exceeds the idle time
of the oldest other free block, so its grace is long in a roomy cache and short
in a tight one. k = 1 is LRU, k → ∞ is OneShotAPIFirst. k = 32 is about the
ratio of chat's to API's typical reuse gap (4.5 s / 0.16 s).

| Mix, blocks | OneShotAPIFirst | Grace0.5 (fixed) | FastAge8 | FastAge32 | FastAge128 | LeCaR3 |
| --- | --- | --- | --- | --- | --- | --- |
| balanced, 1365 | 0.382 | 0.380 | 0.377 | 0.382 | 0.382 | **0.399** |
| balanced, 5461 | 0.558 | 0.564 | **0.574** | 0.567 | 0.561 | **0.574** |
| full, 1365 | 0.348 | 0.318 | 0.335 | 0.341 | 0.345 | 0.348 |
| full, 5461 | 0.484 | 0.497 | 0.495 | 0.498 | 0.494 | **0.502** |

The fixed grace period's collapse at small caches is gone (full, 1365: 0.318
for Grace0.5 and 0.201 for Grace2, vs 0.341 for FastAge32), and most of its
large-cache gain stays. FastAge32 is never more than 0.007 below
OneShotAPIFirst and up to 0.014 above it.

## Improvement over the baselines

| Mix, blocks | LRU | Best baseline | FastAge32 | LeCaR3 | Belady |
| --- | --- | --- | --- | --- | --- |
| balanced, 1365 | 0.334 | 0.337 (LFU) | 0.382 (+14% vs LRU) | 0.399 (+20%) | 0.537 |
| balanced, 5461 | 0.549 | 0.549 (LRU) | 0.567 (+3%) | 0.574 (+4%) | 0.638 |
| full, 1365 | 0.304 | 0.367 (LFU) | 0.341 (+12%) | 0.348 (+14%) | 0.465 |
| full, 5461 | 0.434 | 0.457 (LFU) | 0.498 (+15%) | 0.502 (+16%) | 0.581 |

Against vLLM's default (LRU), the best policies gain 3–20%. Against the best
of LRU/FIFO/LFU in each case, LeCaR3 closes 28–37% of the gap to Belady in
3 of 4 cases. It falls short only where LFU wins (small cache, mostly API
traffic: 0.348 vs 0.367).

## Task 2 on the engine (`task2_engine/`)

The finalists as vLLM evictors (`WorkloadEvictor` in `vllm/core/evictor.py`;
`VLLM_PREFIX_EVICTION_POLICY=ONESHOT|FASTAGE|LECAR3`), 20 engine runs
(`milestone3/run_task2.py`). Each block's workload comes from the request that
cached it. Mean fraction of prompt prefill skipped; every overall value is
within 0.014 of the offline prediction (`results.csv` has both).

| Mix, blocks | LRU | LFU | OneShotAPIFirst | FastAge32 | LeCaR3 | LeCaR3 vs LRU |
| --- | --- | --- | --- | --- | --- | --- |
| balanced, 1365 | 0.331 | 0.340 | 0.376 | 0.381 | **0.394** | +19% |
| balanced, 5461 | 0.550 | 0.471 | 0.553 | 0.568 | **0.579** | +5% |
| full, 1365 | 0.304 | **0.368** | 0.343 | 0.339 | 0.346 | +14% |
| full, 5461 | 0.433 | 0.471 | 0.483 | 0.498 | **0.508** | +17% |

Same ranking as offline: LeCaR3 > FastAge32 > OneShotAPIFirst in 3 of 4
cases; LFU is still best with a small cache and mostly API traffic.

Reproduce: `python milestone3/task2_offline.py m3-results-task1 m3-results-task2`
(about 40 s).
