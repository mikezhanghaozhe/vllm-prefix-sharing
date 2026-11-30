# Milestone 3 results

Small, final results only. Raw runs stay in the gitignored `runs/` folder.

**Engine** = real vLLM with the trace-driven simulator (Milestone 1), replayed
in real time. **Offline** = our Python copy of vLLM's prefix cache
(`milestone3/offline.py`), used to screen policies; it matched the engine
within 0.014 on the Task 2 runs and with a median gap of 0.002 on the 60
stress-test runs (largest 0.032, for LFU).

| Folder | Source | What |
| --- | --- | --- |
| `task1/` | **Engine**, 18 runs | LRU/FIFO/LFU per workload; reuse gaps |
| `task2/` | **Offline** | All 12 policies on both mixes (three figures) |
| `task2_engine/` | **Engine**, 24 runs | The 6 policies run in vLLM (LRU, LFU, OneShotAPIFirst, FastAge32, LeCaR, LeCaR3), with the offline prediction next to each |
| `adaptivity/` | **Offline** | Stress test: LeCaR3 vs LRU/FIFO/LFU/LeCaR on held-out samples over API share, start rate, think time and cache size; Milestone 2 timing re-check |
| `adaptivity_engine/` | **Engine**, 60 runs | 12 of the stress-test environments (one held-out sample), with the offline prediction next to each |

Belady, ProtectReused, APIFirst and FastAge8/128 exist only offline
(Belady needs to know future requests, so it can't run in vLLM).

## Task 1: best policy per workload (engine runs)

`task1/summary.csv`, `task1/reuse_by_workload.csv`. Chat and agent prefer
LRU; the Bailian API trace prefers LFU.

![Task 1: hit fraction per workload and policy](task1/task1_policies.png)

Why: chat and agent reuse their own recent history after one think time; API
requests share a few hot prefixes within a fraction of a second, and 96% of
their blocks are never reused (5,461 blocks, LRU):

![Reuse profile per workload](task1/reuse_by_workload.png)

## Task 2: policies on the mixed traces (offline simulator)

`task2/results.csv` (every policy, overall and per workload) and three
figures, each with LRU, LFU and Belady for reference. Mean fraction of prompt
prefill skipped; the offline simulator matches the engine within 0.008 on all
Task 1 cases. Ties go to the deepest block.

| Group | Policy | Evicts first |
| --- | --- | --- |
| Baselines | LRU / FIFO / LFU | least recently used / earliest cached / fewest hits |
| Hand rule (`policies_handrule.png`) | ProtectReused | blocks never hit, then LRU (hit count only) |
| | APIFirst | all API blocks, then LRU (tag only) |
| | OneShotAPIFirst | API blocks never hit, then LRU (tag + hit count) |
| Grace period (`policies_fastage.png`) | FastAge8 / 32 / 128 | never-hit API blocks age k× faster than other blocks |
| Learned (`policies_learned.png`) | LeCaR | LRU's or LFU's pick, chosen by learned weights (no tag) |
| | LeCaR3 | the same over LRU, LFU and OneShotAPIFirst |
| Reference | Belady (greedy) | the block used furthest in the future |

| Mix, blocks | LRU | FIFO | LFU | ProtectReused | APIFirst | OneShotAPIFirst | FastAge8 | FastAge32 | FastAge128 | LeCaR | LeCaR3 | Belady |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| balanced, 1365 | 0.334 | 0.284 | 0.337 | 0.325 | 0.329 | 0.382 | 0.377 | 0.382 | 0.382 | 0.379 | **0.399** | 0.537 |
| balanced, 5461 | 0.549 | 0.468 | 0.472 | 0.468 | 0.502 | 0.558 | 0.574 | 0.567 | 0.561 | **0.575** | 0.574 | 0.638 |
| full, 1365 | 0.304 | 0.264 | **0.367** | 0.361 | 0.273 | 0.348 | 0.335 | 0.341 | 0.345 | 0.347 | 0.348 | 0.465 |
| full, 5461 | 0.434 | 0.386 | 0.457 | 0.452 | 0.382 | 0.484 | 0.495 | 0.498 | 0.494 | 0.483 | **0.502** | 0.581 |

**Hand rule: the hit count and the tag only work together.**

![Hand rule and its two halves](task2/policies_handrule.png)

- ProtectReused (hit count alone) evicts a turn's newest chat and agent
  blocks, which have 0 hits but are exactly what the next turn needs (chat
  alone at 1365 blocks: 0.382 vs LRU 0.527).
- APIFirst (tag alone) helps chat a lot (full, 5461: chat 0.404 → 0.695) but
  throws away API's hot prefixes (API 0.417 → 0.263).
- OneShotAPIFirst evicts only API blocks that were never reused, and keeps
  most of both gains.

![FastAge with k = 8, 32, 128](task2/policies_fastage.png)

**Grace period: where k = 32 comes from.** OneShotAPIFirst evicts a new API
block at once, but some API blocks get their first reuse within a fraction
of a second. FastAge gives them a grace period that scales with cache
pressure: a never-hit API block goes first once k × its idle time exceeds the
idle time of the oldest other free block. k = 1 is LRU; k → ∞ is
OneShotAPIFirst. k comes from Task 1's reuse gaps: chat's median reuse
gap ÷ API's is 4.54 s ÷ 0.155 s ≈ 29, rounded to 32. k = 8 and 128 (4× either
side) give a hit fraction within 0.007 of k = 32's in every case, so a rough
estimate of k is enough.

![LeCaR and LeCaR3](task2/policies_learned.png)

**Learned: the tag helps sometimes.** LeCaR (no tag) already matches the hand
rule; LeCaR3 adds about 0.02 where chat and agent history is under pressure
(balanced 1365, full 5461) and ties elsewhere. LeCaR3 uses the LeCaR paper's
settings (learning rate 0.45, discount 0.005^(1/N)); over 5 seeds its
results vary by at most 0.009.

## Improvement over the baselines

| Mix, blocks | LRU | Best baseline | FastAge32 | LeCaR3 | Belady |
| --- | --- | --- | --- | --- | --- |
| balanced, 1365 | 0.334 | 0.337 (LFU) | 0.382 (+4.8 points vs LRU) | 0.399 (+6.5) | 0.537 |
| balanced, 5461 | 0.549 | 0.549 (LRU) | 0.567 (+1.8) | 0.574 (+2.5) | 0.638 |
| full, 1365 | 0.304 | 0.367 (LFU) | 0.341 (+3.6) | 0.348 (+4.4) | 0.465 |
| full, 5461 | 0.434 | 0.457 (LFU) | 0.498 (+6.4) | 0.502 (+6.8) | 0.581 |

Against vLLM's default (LRU), LeCaR3 gains +2.5 to +6.8 points (FastAge32
+1.8 to +6.4). Against the best of LRU/FIFO/LFU in each case, LeCaR3 closes
28–37% of the gap to the Belady reference in
3 of 4 cases. It falls short only where LFU wins (small cache, mostly API
traffic: 0.348 vs 0.367).

## Task 2 on the engine (`task2_engine/`)

The finalists as vLLM evictors (`WorkloadEvictor` in `vllm/core/evictor.py`;
`VLLM_PREFIX_EVICTION_POLICY=ONESHOT|FASTAGE|LECAR|LECAR3`), 24 engine runs
(`milestone3/run_task2.py`). Each block's workload comes from the request that
cached it. Mean fraction of prompt prefill skipped; every overall value is
within 0.014 of the offline prediction (`results.csv` has both).

| Mix, blocks | LRU | LFU | OneShotAPIFirst | FastAge32 | LeCaR | LeCaR3 | LeCaR3 vs LRU (points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| balanced, 1365 | 0.331 | 0.340 | 0.376 | 0.381 | 0.377 | **0.394** | +6.3 |
| balanced, 5461 | 0.550 | 0.471 | 0.553 | 0.568 | 0.576 | **0.579** | +2.8 |
| full, 1365 | 0.304 | **0.368** | 0.343 | 0.339 | 0.342 | 0.346 | +4.2 |
| full, 5461 | 0.433 | 0.471 | 0.483 | 0.498 | 0.481 | **0.508** | +7.5 |

![Finalists on the engine](task2_engine/policies_engine.png)

Same ranking as offline: LeCaR3 > FastAge32 > OneShotAPIFirst in 3 of 4
cases; LFU is still best with a small cache and mostly API traffic.

Reproduce: `python milestone3/task2_offline.py runs/m3-task1 runs/m3-task2`
(about 25 s).

## Stress test (`adaptivity/`)

`milestone3/adaptivity.py`: LeCaR3 vs LRU, FIFO, LFU and LeCaR on held-out
samples across API share, start rate, think time and cache size, plus the
Milestone 2 timing re-check (`m2_chat_timing.csv`). Each panel is a think
time (row) and cache size (column); y is LeCaR3 minus the best of
LRU/FIFO/LFU, in points.

![Stress test](adaptivity/adaptivity.png)

Described in
[milestone3/README.md §3](../milestone3/README.md#3-stress-test-does-lecar3-adapt).

## Stress test on the engine (`adaptivity_engine/`)

`milestone3/run_adaptivity.py`: 12 of the stress-test environments on the
engine (one held-out sample), with the offline prediction next to each. y is
LeCaR3 minus the best of LRU/FIFO/LFU, in points.

![Stress test on the engine](adaptivity_engine/adaptivity_engine.png)

LeCaR3 beats LRU in all 12 environments and the best baseline in 11; the
exception is the weak spot found offline (75% API, 1,365 blocks), where LFU
is ahead by 4.3 points. Described in
[milestone3/README.md §3.5](../milestone3/README.md#35-on-the-engine).
