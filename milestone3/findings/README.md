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
| Belady | block used furthest in the future | the future (upper bound) |

| Mix, blocks | LRU | LFU | ProtectReused | APIFirst | OneShotAPIFirst | Belady |
| --- | --- | --- | --- | --- | --- | --- |
| balanced, 1365 | 0.334 | 0.337 | 0.325 | 0.329 | **0.382** | 0.537 |
| balanced, 5461 | 0.549 | 0.472 | 0.468 | 0.502 | **0.558** | 0.638 |
| full, 1365 | 0.304 | **0.367** | 0.361 | 0.273 | 0.348 | 0.465 |
| full, 5461 | 0.434 | 0.457 | 0.452 | 0.382 | **0.484** | 0.581 |

What each aspect does:

- **Hit count alone (ProtectReused) doesn't help.** A chat or agent turn's newest
  blocks have 0 hits but are needed by the next turn, so protecting hit blocks
  evicts exactly them (chat alone at 1365 blocks: 0.382 vs LRU 0.527).
- **The workload tag alone (APIFirst) moves the problem.** Chat and agent gain a
  lot (full mix, 5461: chat 0.404 → 0.695), but API loses its hot prefixes
  (0.417 → 0.263).
- **Tag + hit count (OneShotAPIFirst) keeps most of both.** Only API blocks that
  were never reused go first. Best overall in 3 of 4 cases; the exception is
  the API-heavy mix with the small cache, where LFU wins.
- **Headroom remains.** Belady is 0.10–0.16 higher. API blocks evicted before
  their first reuse are the main loss: OneShotAPIFirst's API hit rate is below
  LRU's in the balanced mix.

Reproduce: `python milestone3/task2_offline.py m3-results-task1 m3-results-task2`
(about 12 s).
