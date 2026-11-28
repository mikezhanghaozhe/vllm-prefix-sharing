# A study of prefix sharing in LLM serving (vLLM v0)

We research on factors and policies affecting prefix sharing in vLLM, v0 (commit: 94d545a1a18e20ea8763a6760194589b8a3c9065). 

There are three major milestones: 1. replace GPU with a **trace-driven simulator** 2. create a client server sending request (ShareGPT data) to vLLM, and test different factors' influences. 3. research on the best policy for mixed workload. 


| Milestone | What | Where |
| --- | --- | --- |
| 1 | Trace-driven simulator behind vLLM's online API | [milestone1/README.md](milestone1/README.md) |
| 2 | Prefix sharing on ShareGPT (single- vs multi-turn; cache size, block size, eviction policy) | [milestone2/README.md](milestone2/README.md), results in [m2-results/](m2-results/README.md) |

## 1. Setup

Needs macOS or Linux, [`uv`](https://docs.astral.sh/uv/) and internet access
(tokenizers and the dataset are downloaded; no model weights are needed). Run
everything from the repository root.

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate
VLLM_USE_PRECOMPILED=1 uv pip install --editable . "transformers==4.47.1"
uv pip install "pytest==8.3.3" "pytest-asyncio==0.24.0" httpx matplotlib
python -c "import vllm; print(vllm.__version__)"
```

- **Python 3.12:** this vLLM commit supports 3.9–3.12 ([installation.rst](https://github.com/vllm-project/vllm/blob/94d545a1a18e20ea8763a6760194589b8a3c9065/docs/source/getting_started/installation.rst#L13)), and `torch==2.5.1` has no 3.13 build.
- **transformers==4.47.1:** vLLM only requires `>= 4.45.2`, which now resolves to 5.x and disables PyTorch support with torch 2.5.1. 4.47.1 is from the same time as this commit.

## 2. Milestone 1: the simulator

**Tests**:

```bash
VLLM_FORCE_SIMULATOR=1 python -m pytest -q tests/simulator tests/core/block/test_prefix_caching_block.py
```

**Demo:** start a server on a one-line trace, then send the prompt from a
second terminal.

In one terminal:
```bash
mkdir -p data
echo '{"prompt": "The quick brown fox", "response": " jumps over the lazy dog."}' > data/m1-demo.jsonl
VLLM_FORCE_SIMULATOR=1 python -m vllm.entrypoints.openai.api_server \
  --model facebook/opt-125m --port 8000 --simulator-trace data/m1-demo.jsonl --enable-prefix-caching
```

Then in a different terminal:
```bash
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model": "facebook/opt-125m", "prompt": "The quick brown fox", "max_tokens": 32}'
```

The reply's `text` is `" jumps over the lazy dog."`. 

## 3. Milestone 2: prefix sharing on ShareGPT

```bash
# 1. Download ShareGPT and build the trace (100 conversations, about a minute)
mkdir -p data runs
curl -fL -o data/ShareGPT_V3_unfiltered_cleaned_split.json \
  https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
python milestone2/prepare.py data/ShareGPT_V3_unfiltered_cleaned_split.json data/sharegpt-trace.json \
  --count 100 --seed 42 --start-rate 2.0 --think-rate 0.2 --context 8192
# → Selected 100 conversations, 66 with follow-ups. Cut 0 conversations at the
#   8192-token limit. Skipped 1 invalid conversations.

# 2. Sanity check: turn 2 of a real conversation reuses turn 1's blocks
python milestone2/check_conversation.py data/sharegpt-trace.json runs/m2-sanity
# → ShareGPT row ...: expected N hit blocks, observed N.

# 3. Run the real sweep (50 server runs in real time, about 1.7 h), then analyze
python milestone2/run.py data/sharegpt-trace.json runs/m2-sweep
python milestone2/analyze.py runs/m2-sweep
```

For a quick check, add `--baseline-only` to `run.py` (2 runs, about 4 min).
Each case starts its own simulator server; if one fails, see its `server.log`.
`run.py` won't overwrite an existing case folder, so use a new folder for each run.

**What is committed:** code, docs, and `m2-results/` (its README and figures).
Downloads and traces go in `data/`, run outputs in `runs/`: both are ignored by
git. To update the committed results, copy the four figures from your run
folder into `m2-results/` and update `m2-results/README.md`.

**Results** are in [`m2-results/`](m2-results/README.md), made with these
commands. A rerun gives the same numbers up to small timing noise (about 0.003
in mean hit fraction); `analyze.py` also writes them to `summary.csv`.

| File | Shows |
| --- | --- |
| `README.md` | Settings and result tables (every case) |
| `baseline_cdfs.png` | Baseline (8 GiB, block 16, LRU): CDFs of hit fraction per request, hits per block, reuse gap |
| `cache_size_sweep.png` | Mean hit fraction vs cache size, per policy (LRU, FIFO, LFU) |
| `block_size.png` | Mean hit fraction vs block size (8, 16, 32), with and without eviction |
| `hit_by_turn.png` | Mean hit fraction by conversation turn |
