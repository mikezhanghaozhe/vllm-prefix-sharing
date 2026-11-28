# Milestone 2

## 0. Changes to vLLM structures and existing codes

| File | Change | Why |
| --- | --- | --- |
| `core/evictor.py` | `FIFO` and `LFU` policies (`RankedEvictor`); `admit` / `hit` hooks on `Evictor` | Task 3 eviction policies. LFU ties evict the deepest block, like vLLM's LRU |
| `core/block/prefix_caching_block.py` | `VLLM_PREFIX_EVICTION_POLICY` picks the policy; `admit` / `evict` events; `record_prefix_hits` | Choose the policy; log cache contents; LFU hit counts |
| | `find_cached_blocks_prefix`: binary search → linear scan | FIFO/LFU can evict a middle block of a prefix, which breaks the binary search (it overcounted FIFO hits by 4.4 points) |
| `core/scheduler.py` | `prefill` event with the hit blocks on a request's first schedule | Per-request hits, from `common_computed_block_nums` (slide 5) |
| `core/block_manager.py`, `core/block/cpu_gpu_block_allocator.py` | Forward reused blocks to `record_prefix_hits` on first schedule | LFU counts; a preempted request re-hitting its own blocks isn't counted |
| `core/block/common.py` | `record_cache_event` writes one JSON line per event to `VLLM_PREFIX_EXPERIMENT_LOG` | The event log `analyze.py` reads |
| `simulator.py` | Trace entries can be `{"prompt_token_ids", "response_token_ids"}` | `run.py` sends pre-tokenized prompts |
| `platforms/__init__.py` | `VLLM_FORCE_SIMULATOR=1` | Use the simulator even on a machine with a GPU |

Cache size (`--simulator-kv-cache-memory-gb`) and block size (`--block-size`) need no new code.

## 1. Prepare the trace (`prepare.py`)

Turns ShareGPT conversations into a trace of token-ID requests that `run.py`
replays. It cleans each conversation (slide 6), builds one request per
assistant reply with the full chat history as the prompt, and gives every turn
a Poisson sending time.

We use `ShareGPT_V3_unfiltered_cleaned_split.json` from
[ShareGPT_Vicuna_unfiltered](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered).

```bash
curl -fL -o ShareGPT_V3_unfiltered_cleaned_split.json \
  https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json

python milestone2/prepare.py ShareGPT_V3_unfiltered_cleaned_split.json sharegpt-trace.json \
  --count 100 --seed 42 --start-rate 2.0 --think-rate 0.2 --context 8192
```

| Option | Meaning |
| --- | --- |
| `--model` | Tokenizer and chat template (default `Qwen/Qwen2.5-0.5B-Instruct`) |
| `--count` | Number of conversations to select |
| `--seed` | Seed for choosing conversations and sending times |
| `--start-rate` | Poisson rate of new conversations (per second) |
| `--think-rate` | Poisson rate of a user's follow-up after an answer (per second) |
| `--context` | Longest prompt + response allowed, in tokens. A longer turn ends its conversation |

Expected output for the command above:
`Selected 100 conversations, 66 with follow-ups. Cut 0 conversations at the 8192-token limit. Skipped 1 invalid conversations.`

## 2. Sanity check (`check_conversation.py`)

Replays the first two turns of one real conversation and checks that turn 2 hits
exactly turn 1's cached blocks, including blocks filled while decoding (slide 9).

```bash
python milestone2/check_conversation.py sharegpt-trace.json m2-sanity
```

## 3. Replay and sweep (`run.py`)

Starts a fresh simulator server per case and replays the trace: each
conversation's first turn at its `arrival_s`, each follow-up `think_s` after
the previous answer. Every case runs single-turn (first turns only) and
multi-turn. A request fails if it doesn't return its trace response's full
length (e.g. a prompt missing from the trace).

```bash
python milestone2/run.py sharegpt-trace.json m2-results            # 46 runs, ~1.5 h
python milestone2/run.py sharegpt-trace.json m2-results --baseline-only
```

Cases: baseline (8 GiB, block 16, LRU); 7 cache sizes (0.125–8 GiB) × LRU,
FIFO, LFU; block sizes 8 and 32 at 0.25 GiB. Each case folder holds
`cache.jsonl` (events), `requests.json`, `config.json` and `server.log`.
`--jobs N` runs N cases at once, but CPU contention changed small-cache
multi-turn results by up to 0.04, so use 1 for the final numbers.

## 4. Metrics and plots (`analyze.py`)

```bash
python milestone2/analyze.py m2-results
```

Per case: `request_metrics.csv` (hit fraction per request), `block_metrics.csv`
(hits per block), `reuse_gaps.csv` (time between reuses of a block). Overall:
`summary.csv`, `baseline_cdfs.png`, `cache_size_sweep.png`, `block_size.png`,
`hit_by_turn.png`.
