# Milestone 2 results

Mean fraction of each prompt's prefill skipped with the prefix cache
(definitions in [milestone2/README.md](../milestone2/README.md)). Made with the
commands in the [root README](../README.md).

## Settings

| Setting | Value |
| --- | --- |
| Trace | ShareGPT, 100 conversations (seed 42) → 355 requests; Qwen2.5-0.5B-Instruct chat template; context 8,192 |
| Timing | Conversations start at 2/s; a user replies 5 s (mean) after each answer (both Poisson) |
| Workloads | Single-turn (first turn of each conversation) and multi-turn (all turns) |
| Cases | Baseline (8 GiB, block 16, LRU); 7 cache sizes × LRU/FIFO/LFU (block 16); block sizes 8 and 32 at 8 GiB and 0.25 GiB (LRU). 50 runs, one at a time. |

## Baseline (8 GiB, block 16, LRU)

| | Single-turn | Multi-turn |
| --- | --- | --- |
| Mean hit fraction | 0.231 | 0.726 |
| Max hit fraction | 0.516 | 0.991 |
| Most-hit block | hit by 99 of 100 requests | hit by 354 of 355 |

**Other samples** (`--seed`, baseline only): the multi-turn baseline for seeds 42, 1, 2, 3, 4 is 0.726,
0.740, 0.715, 0.741, 0.744 (mean 0.733). Professor's 0.757 is
slightly above that range as the model may share a larger header on every prompt.

`baseline_cdfs.png`: distributions of hit fraction, hits per block and reuse
gap. `hit_by_turn.png`: hit fraction by turn.

## Cache size × policy (block 16, multi-turn)

| Cache (GiB / blocks) | LRU | FIFO | LFU | Evictions (LRU / FIFO / LFU) |
| --- | --- | --- | --- | --- |
| 0.125 / 682 | **0.401** | 0.371 | 0.299 | 14,624 / 14,867 / 16,904 |
| 0.25 / 1,365 | **0.522** | 0.488 | 0.422 | 11,314 / 11,649 / 14,108 |
| 0.5 / 2,730 | **0.676** | 0.603 | 0.540 | 6,728 / 7,412 / 10,396 |
| 1 / 5,461 | **0.726** | 0.707 | 0.700 | 3,137 / 3,278 / 3,983 |
| 2 / 10,922 | 0.726 | 0.726 | 0.726 | 0 |
| 4 / 21,845 | 0.726 | 0.726 | 0.726 | 0 |
| 8 / 43,690 | 0.726 | 0.726 | 0.726 | 0 |

Single-turn is 0.231 for every cache size and policy. Figure: `cache_size_sweep.png`.

## Block size (LRU)

| Block size | Single-turn | Multi-turn, 8 GiB (no eviction) | Multi-turn, 0.25 GiB (eviction) |
| --- | --- | --- | --- |
| 8 | 0.346 | 0.764 | 0.561 |
| 16 | 0.231 | 0.726 | 0.522 |
| 32 | 0.000 | 0.652 | 0.440 |

Single-turn is the same at both memory sizes, so its two lines overlap in
`block_size.png`.
