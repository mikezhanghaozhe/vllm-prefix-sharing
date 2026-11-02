# Milestone 2: Restoring the Data

The raw ShareGPT dataset and generated experiment files are intentionally
excluded from Git because they are large or can be reproduced. This README
explains how to recreate them after cloning the repository.

Run all commands below **from the repository root**, not from inside
`milestone2/`. First activate the project's Python environment (see
`ENV_SETUP.md` in the repository root):

```bash
source .venv/bin/activate
```

## 1. Download the ShareGPT dataset

Source: [ShareGPT_Vicuna_unfiltered on Hugging Face](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered).

The experiment uses the file
`ShareGPT_V3_unfiltered_cleaned_split.json`, downloaded locally as
`milestone2/data/sharegpt.json`. Its download size is approximately 673 MB
(642 MiB). The URL below pins the dataset revision for reproducibility.

```bash
mkdir -p milestone2/data
curl --fail --location --retry 3 \
  "https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/d0b3d00ce89feef10007c44035ed3bf2d0992c74/ShareGPT_V3_unfiltered_cleaned_split.json" \
  --output milestone2/data/sharegpt.json
```

Optional integrity check:

```bash
sha256sum milestone2/data/sharegpt.json
```

Expected SHA-256:
`35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4`

## 2. Regenerate the prepared traces

The code uses a streaming JSON reader so it does not need to load the entire
dataset into RAM. Install the data-processing dependency if it is missing:

```bash
uv pip install ijson
```

Prepare the single-turn and multi-turn traces:

```bash
python milestone2/prepare_trace.py
```

This creates:

- `milestone2/data/prepared/single_turn.jsonl`
- `milestone2/data/prepared/multi_turn.jsonl`

With the current selection and token-length limits, the expected output is
**44 single-turn requests** and **136 multi-turn requests** from 44
conversations. Prompt formatting uses the
`Qwen/Qwen2.5-0.5B-Instruct` tokenizer and chat template, which may be
downloaded on first use.

You do **not** need to run `sharegpt_loader.py` separately to generate files;
it is a loader used by `prepare_trace.py`.

## 3. Regenerate experiment results (optional)

The files under `milestone2/results/` are outputs, not required inputs.
After installing and testing the project's simulator, stop any existing vLLM
server and run the experiment driver. It starts and stops the simulator server
automatically.

```bash
python milestone2/run_cache_sweep.py --policies lru
python milestone2/run_cache_sweep.py --policies fifo lfu
```

The two runs generate timestamped directories under
`milestone2/results/sweeps/`, each containing client logs, server cache
measurements, block-reuse events, and `summary.csv`. The sweep scripts also
generate cache-reuse and latency graphs.

To combine the results, find the two generated summary files:

```bash
find milestone2/results/sweeps -name summary.csv
```

Then pass the LRU summary and FIFO/LFU summary to:

```bash
python milestone2/compare_eviction_policies.py --summaries PATH_TO_LRU_SUMMARY.csv PATH_TO_FIFO_LFU_SUMMARY.csv
```

The comparison files are written to
`milestone2/results/analysis/eviction_policies/`.

The simulated timings can vary between runs because requests are scheduled
concurrently. The replay workload uses a fixed random seed by default, but
identical timing measurements are not guaranteed.
