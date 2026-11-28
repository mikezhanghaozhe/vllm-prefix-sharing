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

Reproduce: `python milestone3/task2_offline.py m3-results-task1 m3-results-task2`
(about 20 s).
