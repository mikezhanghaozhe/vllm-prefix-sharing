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
