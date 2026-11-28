# Milestone 3 results

## Task 1: token hit rate per workload

| workload | LRU | FIFO | LFU | WARD | best |
|---|---|---|---|---|---|
| chat | 0.823 | 0.815 | 0.823 | 0.823 | LRU / LFU / WARD |
| agent | 0.920 | 0.920 | 0.920 | 0.920 | tie |
| coding | 0.942 | 0.942 | 0.942 | 0.942 | tie |
| bailian_chat | 0.287 | 0.263 | 0.296 | 0.276 | LFU |
| bailian_api | 0.439 | 0.440 | 0.465 | 0.458 | LFU |
| bailian_think | 0.124 | 0.123 | 0.130 | 0.131 | WARD |
| bailian_coder | 0.109 | 0.105 | 0.130 | 0.131 | LFU / WARD |

Evictions per run:

| workload | LRU | FIFO | LFU | WARD |
|---|---|---|---|---|
| chat | 1508 | 1528 | 1520 | 1508 |
| agent | 0 | 0 | 0 | 0 |
| coding | 0 | 0 | 0 | 0 |
| bailian_chat | 15396 | 15862 | 15090 | 15657 |
| bailian_api | 89241 | 88921 | 85094 | 86094 |
| bailian_think | 183637 | 182993 | 179520 | 180800 |
| bailian_coder | 180198 | 180324 | 177158 | 177065 |

## Task 2: mixed workload, token hit rate

| policy | all | chat | agent | coding | bailian_api |
|---|---|---|---|---|---|
| LRU | 0.658 | 0.218 | 0.707 | 0.896 | 0.420 |
| FIFO | 0.629 | 0.194 | 0.666 | 0.844 | 0.423 |
| LFU | 0.653 | 0.224 | 0.739 | 0.854 | 0.450 |
| WARD | 0.671 | 0.206 | 0.782 | 0.901 | 0.433 |
| WARD:cls=infer | 0.670 | 0.221 | 0.752 | 0.897 | 0.439 |
