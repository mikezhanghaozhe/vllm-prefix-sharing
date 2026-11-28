# vLLM Prefix Sharing

This project replays recorded language-model responses through the vLLM v0
scheduler and KV cache on a CPU machine. Milestone 1 verifies the trace-driven
simulator through the online API. Milestone 2 uses it to measure prefix sharing
on single-turn and multi-turn ShareGPT workloads.

## 1. Install the project

Use a Linux shell or WSL2 with `uv`, `curl`, and internet access. Open a
terminal in the submitted repository root, where `setup.py` is located.
The first run downloads model configuration and tokenizer files from
Hugging Face. The simulator runs without loading model weights.

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate
VLLM_USE_PRECOMPILED=1 uv pip install --editable . "transformers==4.47.1"
uv pip install "pytest==8.3.3" "pytest-asyncio==0.24.0" httpx matplotlib
python -c "import vllm; print(vllm.__version__)"
```

## 2. Milestone 1 — Verify the online simulator

Run the simulator tests from the repository root. These cover trace replay,
continuous batching, prefix caching, preemption, and the online endpoints.

```bash
VLLM_FORCE_SIMULATOR=1 VLLM_USE_V1=0 python -m pytest tests/simulator -q \
  -k 'not test_online_replay_reports_exact_shared_prefix'
```

To see the online replay directly, create a one-line trace and start the server.

```bash
cat > m1-demo.jsonl <<'TRACE'
{"prompt":"The quick brown fox","response":" jumps over the lazy dog."}
TRACE

VLLM_FORCE_SIMULATOR=1 VLLM_USE_V1=0 python -m vllm.entrypoints.openai.api_server \
  --model facebook/opt-125m --host 127.0.0.1 --port 8000 \
  --simulator-trace m1-demo.jsonl --enable-prefix-caching
```

Once the server is ready, run this request in a second terminal.

```bash
curl -sS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"facebook/opt-125m","prompt":"The quick brown fox","max_tokens":32}'
```

The response should contain `"text":" jumps over the lazy dog."` in its first
choice. Press **Ctrl+C** in the server terminal when finished.

## 3. Milestone 2 — Replay ShareGPT and sweep the cache parameters

Return to the repository root with the virtual environment active. Download
the ShareGPT JSON file and prepare a trace.

```bash
curl -fL https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json \
  -o ShareGPT_V3_unfiltered_cleaned_split.json

python milestone2/prepare.py ShareGPT_V3_unfiltered_cleaned_split.json sharegpt-trace.json \
  --count 100 --seed 42 --rate 10 --think-time 5 --context 2048
```

The prepared trace uses the Qwen2.5-0.5B-Instruct chat template. Both workloads
use the same conversations and conversation start times. Single-turn replay
sends only the first turn. For ShareGPT, conversation start times are a
Poisson process with `--rate` conversations per second. Each follow-up is sent
after the previous response finishes plus an exponential think time with mean
`--think-time` seconds (default 5). User messages with numeric `timestamp` values in seconds use their recorded
offsets from the earliest selected turn. Regenerate older prepared traces.

Check one real conversation before running the sweep:

```bash
python milestone2/check_conversation.py sharegpt-trace.json m2-sanity
```

The warm run sends the first two turns of one conversation and checks that the
second turn hits the physical block IDs and hashes the first turn cached,
including blocks filled during decoding. Inspect its `cache.jsonl`.

Run the experiments and analyze the results. The runner starts a fresh local
server for each case and checks the completion reason and reported output length.

```bash
python milestone2/run.py sharegpt-trace.json m2-results
python milestone2/analyze.py m2-results
```

The full run compares single-turn and multi-turn workloads. It sweeps 7 KV
cache sizes (0.0625–8 GiB) for LRU, FIFO and LFU eviction, plus block sizes
8, 16 and 32, and takes roughly 3× longer than before (46 server runs). LFU
breaks ties by evicting the deepest block first (like vLLM's LRU), while FIFO
evicts strictly by admission order. For a quicker check,
pass `--baseline-only` to `run.py`. Use a new output directory for each run.
If a case fails, check its `server.log` under the output directory.

| Output under `m2-results/` | What to inspect |
| --- | --- |
| `baseline_cdfs.png` | Baseline distributions of cached prompt fraction, hits per block (symlog axis), and time between hits within a cache residency |
| `cache_size_sweep.png` | Mean cached prompt fraction against KV cache size in blocks, one line per eviction policy |
| `block_size.png` | Mean cached prompt fraction for block sizes 8, 16 and 32 (8 GiB, LRU) |
| `hit_by_turn.png` | Mean cached prompt fraction by turn number in the multi-turn baseline |
| `summary.csv` | Request counts, configurations, `num_gpu_blocks`, mean cached prompt fraction, and `token_weighted_hit_rate` for each case |
| `*/request_metrics.csv`, `*/block_metrics.csv`, `*/reuse_gaps.csv` | Individual measurements behind the plots |

To check the M2 allocator and online replay tests directly, run:

```bash
VLLM_FORCE_SIMULATOR=1 VLLM_USE_V1=0 python -m pytest -q \
  tests/core/block/test_prefix_caching_block.py \
  tests/simulator/test_simulator.py::test_online_replay_reports_exact_shared_prefix
```

## 4. Milestone 3 — Heterogeneous workloads and eviction

Milestone 3 replays five workloads through the same simulator, compares LRU,
FIFO and LFU on each (Task 1), and evaluates a workload-aware eviction policy
on a mix of them (Task 2). Every request id carries its workload tag
(`<workload>@...`), which the policy reads.

Install the extra dependency and download the Bailian production traces.
AgentBank and CC-Bench are downloaded from Hugging Face on first use.

```bash
uv pip install "pyarrow==17.0.0" huggingface_hub   # pyarrow >= 18 needs NumPy 2
mkdir -p data/raw/bailian
for t in traceA traceB; do
  curl -fL -o data/raw/bailian/qwen_${t}_blksz_16.jsonl \
    https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main/qwen_${t}_blksz_16.jsonl
done
```

Build the five traces with seed `S` (0, and 1 for a second sample), then tag
the chat trace and build the mix. The Bailian traces use real timestamps, so
the seed does not change them.

```bash
S=0
python milestone2/prepare.py ShareGPT_V3_unfiltered_cleaned_split.json data/chat-raw-s$S.json \
  --count 100 --seed $S --rate 0.33 --think-time 5 --context 2048
python milestone3/workloads.py agentbank data/agent-s$S.json --seed $S
python milestone3/workloads.py ccbench   data/coding-s$S.json --seed $S
python milestone3/workloads.py bailian   data/bailian_chat-s$S.json --seed $S \
  --trace data/raw/bailian/qwen_traceA_blksz_16.jsonl --workload bailian_chat --start 0
python milestone3/workloads.py bailian   data/bailian_api-s$S.json --seed $S \
  --trace data/raw/bailian/qwen_traceB_blksz_16.jsonl --workload bailian_api --start 0 \
  --session-sample 0.12
python milestone3/mix.py data/chat-s$S.json chat=data/chat-raw-s$S.json
python milestone3/mix.py data/mix-s$S.json chat=data/chat-raw-s$S.json \
  agent=data/agent-s$S.json coding=data/coding-s$S.json \
  bailian_chat=data/bailian_chat-s$S.json bailian_api=data/bailian_api-s$S.json --seed $S
```

`mix.py OUT NAME=PATH[:FRACTION] ...` keeps a random fraction of each trace's
conversations (default all) and prefixes every request id with `NAME@`.

Profile each workload alone in a near-unlimited cache (8 GiB, LRU), which also
fits the workload-aware policy's parameters, then run the two tasks. `S1` and
`S2` are KV cache sizes in GiB (at least 0.375 GiB, since CC-Bench needs
`--max-model-len 32768`). Each case is skipped if it already finished, so an
interrupted run can be resumed.

```bash
python milestone3/run.py profile m3-results data/{chat,agent,coding,bailian_chat,bailian_api}-s0.json
python milestone3/analyze.py m3-results
python milestone3/run.py task1 m3-results --memory S1 data/{chat,agent,coding,bailian_chat,bailian_api}-s0.json
python milestone3/run.py task2 m3-results --memory S1 S2 \
  --params m3-results/workload_params.json data/mix-s0.json
python milestone3/analyze.py m3-results
```

| Output under `m3-results/` | What to inspect |
| --- | --- |
| `workload_profile.csv` | Per workload: requests, prompt tokens, footprint (distinct blocks), token-weighted hit rate, reuse probability, reuse gap mean / median / p90 |
| `workload_params.json` | Fitted reuse probability and mean reuse gap per workload, read by the `WORKLOAD` policy |
| `profile_reuse_gaps.png` | CDF of reuse gaps per workload |
| `task1_summary.csv`, `task1_policies.png` | Token-weighted hit rate of LRU, FIFO and LFU per workload at one cache size; `best` marks the winner |
| `task2_summary.csv` | Mixed workload: overall and per-workload hit rate for each cache size and policy |
| `task2_policies.png` | Overall hit rate against cache size, one line per policy |
| `task2_by_workload.png` | Per-workload hit rate at the smallest cache size |

The workload-aware policy (`VLLM_PREFIX_EVICTION_POLICY=WORKLOAD`) keeps one
LRU queue per workload and evicts the queue head least likely to be reused
soon, `p_w · exp(-idle / m_w)`, where `p_w` is the workload's reuse
probability and `m_w` its mean reuse gap. With a single workload it is LRU.

Assumptions:

- AgentBank has no stored instruction prompt; one is rebuilt per environment
  from a fixed instruction plus 2 held-out demonstrations. Tool latency between
  steps is Exp(1 s).
- CC-Bench logs lack Claude Code's system prompt and tool definitions; a shared
  12,000-token synthetic block stands in (the logs' usage field shows ~12.3K
  input tokens on every first call). Real delays are capped at 30 s; 20
  sessions, ≤ 30 calls each.
- Bailian has block hashes, not text; each hash id becomes 16 synthetic tokens,
  reproducing the production sharing. Responses come from the next turn when it
  extends the prompt. Each trace uses its first 5 minutes.
- ShareGPT: Poisson conversation starts (0.33/s) and exponential think time
  (mean 5 s) between turns.
- The workload-aware policy's parameters are fitted on the profile runs of the
  same traces that make up the mix (a limitation).
- Requests are tagged by the client (`<workload>@...`). In production the tag
  could instead be inferred from the request's first block (its system prompt /
  template); this was not implemented.
