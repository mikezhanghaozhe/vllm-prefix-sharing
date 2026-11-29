# Milestone 3 results

Small, final results only. Raw runs stay in the gitignored `runs/` folder.

**Engine** = real vLLM with the trace-driven simulator (Milestone 1), replayed
in real time. **Offline** = our Python copy of vLLM's prefix cache
(`milestone3/offline.py`), used to screen policies; it matched the engine
within 0.014 on every case we compared.

| Folder | Source | What |
| --- | --- | --- |
| `task1/` | **Engine**, 18 runs | LRU/FIFO/LFU per workload; reuse gaps |
| `task2/` | **Offline** | All 12 policies on both mixes (three figures) |
| `task2_engine/` | **Engine**, 20 runs | The 5 policies implemented in vLLM (LRU, LFU, OneShotAPIFirst, FastAge32, LeCaR3), with the offline prediction next to each |
| `robustness/` | **Offline** (+ one 4-run engine spot check, in milestone3 README §11) | Held-out samples, API shares, cache sizes |
| `timing/` | **Offline** | Other sending times |
| `adaptivity/` | **Offline** | LeCaR3 vs LRU/FIFO/LFU over API share, start rate, think time and cache size |

Belady, ProtectReused, APIFirst, FastAge8/128 and LeCaR exist only offline
(Belady needs to know future requests, so it can't run in vLLM).

## Task 1: best policy per workload (engine runs)

`task1/summary.csv`, `task1/reuse_by_workload.csv`, `task1/task1_policies.png`.
Chat and agent prefer LRU; the Bailian API trace prefers LFU. Chat and agent
reuse their own recent history; API requests share a few hot prefixes, and 96%
of their blocks are never reused.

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
| Upper bound | Belady | the block used furthest in the future |

| Mix, blocks | LRU | FIFO | LFU | ProtectReused | APIFirst | OneShotAPIFirst | FastAge8 | FastAge32 | FastAge128 | LeCaR | LeCaR3 | Belady |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| balanced, 1365 | 0.334 | 0.284 | 0.337 | 0.325 | 0.329 | 0.382 | 0.377 | 0.382 | 0.382 | 0.379 | **0.399** | 0.537 |
| balanced, 5461 | 0.549 | 0.468 | 0.472 | 0.468 | 0.502 | 0.558 | 0.574 | 0.567 | 0.561 | **0.575** | 0.574 | 0.638 |
| full, 1365 | 0.304 | 0.264 | **0.367** | 0.361 | 0.273 | 0.348 | 0.335 | 0.341 | 0.345 | 0.347 | 0.348 | 0.465 |
| full, 5461 | 0.434 | 0.386 | 0.457 | 0.452 | 0.382 | 0.484 | 0.495 | 0.498 | 0.494 | 0.483 | **0.502** | 0.581 |

**Hand rule: the hit count and the tag only work together.**
- ProtectReused (hit count alone) evicts a turn's newest chat and agent
  blocks, which have 0 hits but are exactly what the next turn needs (chat
  alone at 1365 blocks: 0.382 vs LRU 0.527).
- APIFirst (tag alone) helps chat a lot (full, 5461: chat 0.404 → 0.695) but
  throws away API's hot prefixes (API 0.417 → 0.263).
- OneShotAPIFirst evicts only API blocks that were never reused, and keeps
  most of both gains.

**Grace period: where k = 32 comes from.** OneShotAPIFirst evicts a new API
block at once, but some API blocks get their first reuse within a fraction
of a second. FastAge gives them a grace period that scales with cache
pressure: a never-hit API block goes first once k × its idle time exceeds the
idle time of the oldest other free block. k = 1 is LRU; k → ∞ is
OneShotAPIFirst. k comes from Task 1's reuse gaps: chat's median reuse
gap ÷ API's is 4.54 s ÷ 0.155 s ≈ 29, rounded to 32. k = 8 and 128 (4× either
side) are within 0.007 of k = 32 in every case, so the result does not hinge
on the exact value.

**Learned: the tag helps sometimes.** LeCaR (no tag) already matches the hand
rule; LeCaR3 adds about 0.02 where chat and agent history is under pressure
(balanced 1365, full 5461) and ties elsewhere. LeCaR3 uses the LeCaR paper's
settings (learning rate 0.45, discount 0.005^(1/N)); over 5 seeds its
results vary by at most 0.009.

**Other ideas we tried and dropped** (code in commit `7986a2b`,
`milestone3/offline.py`): learned reuse odds per class (ClassOdds, with and
without reuse speed), a fixed grace period (Grace, τ = 0.5/1/2 s), idle time
in units of each workload's typical gap (NormalizedIdle), protecting blocks
shared across conversations (SharedFirst), equal cache shares per workload
(EqualQuota) and ARC. None beat the policies above. The lessons: reuse odds
need reuse speed too, or fresh history looks unlikely to be reused; a fixed
grace period collapses in small caches (which is why FastAge scales with
cache pressure).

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

Reproduce: `python milestone3/task2_offline.py runs/m3-task1 runs/m3-task2`
(about 25 s).

## Robustness and timing (`robustness/`, `timing/`)

The held-out re-test (`milestone3/robustness.py`) and the sending-time
sensitivity check (`milestone3/timing.py`) are described in
[milestone3/README.md §11](../milestone3/README.md#11-how-we-know-the-findings-are-valid).
