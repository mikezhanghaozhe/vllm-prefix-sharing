# Milestone 3, Task 1: the best eviction policy for each workload

## What was added

| File | Role |
|---|---|
| `experiments/build_agentbank_trace.py` | AgentBank -> agent workload (8 environments, per-task system prompt + demos) |
| `experiments/build_ccbench_trace.py` | CC-Bench Claude Code logs -> coding-agent workload (real tool delays) |
| `experiments/build_bailian_trace.py` | Qwen-Bailian production traces (chat / API / thinking / coder) -> workloads with real timestamps |
| `experiments/workload_common.py` | Shared format, synthetic tokens, helpers |
| `vllm/prefix_tracker.py` | Records each request's and each block's workload tag (`"w"` in the events) |
| `vllm/simulator.py` | Passes the `workload` tag through; interns tokens; skips text keys for long token prompts |
| `experiments/client_simulator.py` | Per-request `delay`, `think_mean`, absolute `arrival_time`; time scaling for all of them |
| `experiments/analyze_run.py` | `by_workload` breakdown in `summary.json` |
| `experiments/offline_cache_sim.py` | Fast offline replay of a run's requests: LRU / LFU / FIFO at many capacities, plus Belady's optimum |
| `experiments/m3_experiments.py` | Runs Task 1 (engine runs + offline sweeps), resumable |
| `experiments/plot_m3.py` | Task 1 figures and a markdown summary table |
| `tests/simulator/test_m3.py` | 12 tests (builders, client timing, offline simulator, workload tags) |

## Setup and build

Activate the environment first (see `ENV_SETUP.md`): `source .venv/bin/activate`.

```bash
uv pip install matplotlib pyarrow
pytest tests/simulator/ -q                     # 61 tests

python experiments/build_agentbank_trace.py    # data/agentbank.jsonl  (5.5M prompt tokens)
python experiments/build_ccbench_trace.py      # data/ccbench.jsonl    (74 sessions, 26M)
# Bailian: download the four traces (Git LFS), then cut a 10-minute window of each
for t in traceA traceB thinking coder; do
  curl -sL -o data/raw/bailian/qwen_${t}_blksz_16.jsonl \
    https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main/qwen_${t}_blksz_16.jsonl
done
python experiments/build_bailian_trace.py --trace data/raw/bailian/qwen_traceA_blksz_16.jsonl --duration 600 --out data/bailian_chat.jsonl
python experiments/build_bailian_trace.py --trace data/raw/bailian/qwen_traceB_blksz_16.jsonl --duration 600 --out data/bailian_api.jsonl
python experiments/build_bailian_trace.py --trace data/raw/bailian/qwen_thinking_blksz_16.jsonl --duration 600 --out data/bailian_think.jsonl
python experiments/build_bailian_trace.py --trace data/raw/bailian/qwen_coder_blksz_16.jsonl --duration 600 --out data/bailian_coder.jsonl
```
The chat workload is M2's `data/sharegpt_multi.jsonl`.

## Run

```bash
nohup caffeinate -i python experiments/m3_experiments.py task1 --jobs 2 > m3_task1.log 2>&1 &
python experiments/plot_m3.py                  # figures/m3/*.png + summary.md
```
7 workloads x {LRU, LFU, FIFO} = 21 engine runs at block size 16 and one
cache size for every workload (`--cache-tokens`, default 256K tokens); only
the policy changes, as the handout allows. They run in real time
(`--time-scale 1`) because Bailian and CC-Bench carry real timing, and the M2
report showed that 4x runs can reorder policies. Each takes about 10 to 20
minutes. Then each workload's offline sweep (5 capacities, plus Belady) uses
its LRU run as the timing.

Figures: `t1_policy_hit_rate` (hit rate per workload and policy, Belady at the
same size), `t1_capacity_curves` (hit rate vs cache size), `t1_reuse_gap_cdf`
(time between reuses), `t1_reuse_portion` (unlimited-cache hit rate, blocks
never reused), `t1_hit_fraction_cdf` (per-request sharing).

## Workload construction: assumptions to state in the report

* **AgentBank** stores trajectories without the agent's instruction prompt.
  We rebuild one per environment: a fixed ReAct instruction plus 2
  demonstration trajectories of that environment, held out from the replay
  (`--icl-examples`). This creates the cross-trajectory sharing that agent
  frameworks have. Environment latency between steps: Exponential(1 s).
* **CC-Bench** logs lack Claude Code's system prompt and tool definitions,
  but the usage field shows ~12.3K input tokens on every session's first
  call. A shared block of 12,000 synthetic tokens stands in for it. Delays
  between calls are the session's real tool / user times (capped at 300 s).
  Contexts are cut at 32K tokens (Qwen2.5-0.5B's limit), and 74 of the 370
  sessions are used: every call resends the system prompt, so all 370 would
  be 135M prompt tokens.
* **Bailian** has block hashes instead of text. Each hash id becomes 16
  synthetic tokens, so vLLM's content hashes reproduce the production
  sharing exactly. A turn's response is taken from the next turn's prompt
  when it extends this one, so multi-turn reuse of decode blocks works. A
  10-minute window of each trace is used.

## Validation

* Offline vs engine, ShareGPT multi-turn, LRU, 8 GiB cache: 83.93% vs 84.01%
  token hit rate. Offline rankings at 256K match the M2 report (LRU > FIFO > LFU).
* Belady is checked to be an upper bound for every policy in the tests.
