# A study of prefix sharing in LLM serving (vLLM v0)

We research on factors and policies affecting prefix sharing in vLLM, v0 (commit: 94d545a1a18e20ea8763a6760194589b8a3c9065). 

There are three major milestones: 1. replace GPU with a **trace-driven simulator** 2. create a client server sending request (ShareGPT data) to vLLM, and test different factors' influences. 3. research on the best policy for mixed workload. 

The central problem is an eviction policy that adapts to the workload and the environment:
- **Sub-problem 1, the environment:** how cache size, block size and arrival speed change reuse (Milestone 2).
- **Sub-problem 2, the workloads:** how chat, agent and API requests reuse the cache, alone and when they share it (Milestone 3, Task 1).
- **Goal:** an adaptive policy for the mix, then a stress test of it (Milestone 3, Task 2).


| Milestone | What | Where |
| --- | --- | --- |
| 1 | Trace-driven simulator behind vLLM's online API | [milestone1/README.md](milestone1/README.md) |
| 2 | Prefix sharing on ShareGPT (single- vs multi-turn; cache size, block size, eviction policy) | [milestone2/README.md](milestone2/README.md), results in [m2-results/](m2-results/README.md) |
| 3 | Eviction policies for chat, agent and API workloads, alone and mixed | [milestone3/README.md](milestone3/README.md), results in [m3-results/](m3-results/README.md) |

Limitations of the whole study: [section 5](#5-limitations).

## 1. Setup

Needs macOS or Linux, [`uv`](https://docs.astral.sh/uv/) and internet access
(tokenizers and the dataset are downloaded; no model weights are needed). Run
everything from the repository root.

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate
VLLM_USE_PRECOMPILED=1 uv pip install --editable . "transformers==4.47.1"
uv pip install "pytest==8.3.3" "pytest-asyncio==0.24.0" httpx matplotlib pyarrow
python -c "import vllm; print(vllm.__version__)"
```

- **Python 3.12:** this vLLM commit supports 3.9–3.12 ([installation.rst](https://github.com/vllm-project/vllm/blob/94d545a1a18e20ea8763a6760194589b8a3c9065/docs/source/getting_started/installation.rst#L13)), and `torch==2.5.1` has no 3.13 build.
- **transformers==4.47.1:** vLLM only requires `>= 4.45.2`, which now resolves to 5.x and disables PyTorch support with torch 2.5.1. 4.47.1 is from the same time as this commit.

## 2. Milestone 1: the simulator

**Tests**:

```bash
VLLM_FORCE_SIMULATOR=1 python -m pytest -q tests/simulator tests/core/block/test_prefix_caching_block.py \
  tests/core/block/test_workload_evictor.py   # last file: Milestone 3 evictors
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

## 4. Milestone 3: mixed workloads

Inputs (AgentBank and the Bailian trace) and all commands are in
[milestone3/README.md, appendix](milestone3/README.md#appendix-code-and-how-to-run-it). Engine runs
take about 2½ h in total (Task 1 ~1 h, Task 2 ~90 min), plus ~4.5 h for the engine stress test; the offline scripts take a few minutes. Results are
committed in [`m3-results/`](m3-results/README.md) (small CSVs, force-added
because `*.csv` is gitignored, and figures); raw runs stay in `runs/`.

## 5. Limitations

Decisions that limit how far the results carry over to real serving.

**Data preparation**
- **Small samples.** For these experiments, we use 100 ShareGPT conversations, 100 AgentBank trajectories
  and 120 s of the Bailian trace. Main results use one sample (seed 42). We
  re-tested Task 2 offline on 5 more samples, and M2's baseline on 5 seeds.
- **Made-up sending times.** ShareGPT and AgentBank have no timestamps. New
  conversations start as a Poisson process at 2/s and each follow-up answer is sent after an exponential think time with a mean of 5 s. In reality, agents likely answer much faster. When we vary both in Milestone 3 (offline), the start time barely changes LeCaR3's gain over LRU, while think time does: with 0.5 s agent turns the gain over LRU falls from +2.7 to +1.3 points. LeCaR3 stays at least as good as LRU in 129 of 144 environments and is never more than 0.5 points worse, so the rankings hold; only the size of the gain changes.
- **Context limit 8,192 tokens.** We limit conversations to a maximum turn, although none are cut off in our samples. Additionally, longer API requests are dropped, which occur in 10 of our 3,076 samples.
- **Cleaning.** System messages and conversations that don't alternate between
  user and assistant are dropped; prompts use Qwen2.5's chat template, so the
  shared system-prompt block comes from that template (other models share
  more or less).
- **Agent sample.** 3 of AgentBank's 16 tasks, sampled in proportion to their
  size (about 49 webshop, 48 alfworld, 3 intercode_bash).
- **API trace rebuilt from hashes.** Trace B has no text, only one hash per 16-token block, so each hash becomes 16 synthetic tokens. This means requests share exactly the same blocks as in the real trace, but the tokens themselves are not the real text. All rows of
  type "api" and "text" are treated as one workload. Answers use synthetic
  tokens that never match a later prompt. Only trace B and 2 of its 120 minutes
  are used (other windows only in the offline re-test).
- **Mixes.** Workloads are overlaid on one timeline starting at 0, in two
  ratios (75% and 43% API requests); the offline re-test adds 0/25/50/75%.

**Simulator and vLLM**
- **No compute time.** The simulator answers in about 0.06 s, so there is no
  realistic batching, queueing or preemption pressure, and a cache hit saves no
  time. We measure hit fraction, not latency or throughput.
- **Simulated memory.** Cache size is simulated KV memory ÷ bytes per block
  for Qwen2.5-0.5B. We set our cache sizes to be small (0.125–1 GiB) on purpose so eviction
  happens with our small traces.
- **One vLLM version.** vLLM v0 at commit 94d545a is used for these experiments, but v1 caches and evicts
  differently.
- **Real-time replay on a CPU.** Results vary by about 0.003 between runs (up
  to 0.016 for the smallest caches). Runs must go one at a time; parallel runs
  compete for CPU and shift timing.
- **Our vLLM changes.** FIFO and LFU need a linear-scan prefix lookup (slower
  than vLLM's; overhead not measured). LFU counts a block's hits only when a
  request is first scheduled, and resets when it is evicted.
- **Workload tag from our client.** The cache learns a request's workload from
  the request ID prefix we set. A real server would need a reliable signal
  (tenant, API key, endpoint); mislabelled requests are not studied.

**Analysis**
- **Main metric is per request.** The mean hit fraction weights every request
  equally, so in the full mix the API (75% of requests) dominates the overall
  number; we also report per workload.
- **Hits are counted once.** Hits are counted once when a request is first scheduled, and recomputation
  after preemption is ignored.
- **Policies designed on the reported cases.** Mitigated by the stress test
  (5 held-out samples across API shares, arrival rates, think times and cache
  sizes), which is offline; 12 of its environments were rerun on the engine
  (one held-out sample).
- **Gains depend on cache pressure.** LeCaR3's gain over LRU averages +3.3
  points with a 1,365-block cache but +0.7 points with 16,384 blocks, so the
  headline +3 to +8 points is a tight-cache result.
- **Ablation gap.** We did not test a fixed tag-split rule (API by LFU,
  conversations by LRU) or LeCaR3 with frozen weights, so we can't yet
  separate the value of the tag-aware rules from the value of learning.
- **Offline simulator.** A simulator script is used to initially screen through many possible policies, before they are run on the engine. For policies that passed, the simulator matches the engine within
  0.014 on Task 2 and with a median gap of 0.002 on the engine stress test
  (largest 0.032, for LFU), with a fixed answer time.
- **Belady is a greedy reference, not a proven optimum.** It evicts the block needed furthest in the future, which is optimal when every block hit counts on its own. In prefix caching a block only counts if all blocks before it also hit, so a better eviction policy could exist.
