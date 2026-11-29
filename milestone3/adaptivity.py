"""M3 Task 2: does LeCaR3 adapt to different request environments? (offline)

LeCaR3 is frozen and compared with LRU, FIFO and LFU on held-out samples
(seeds 1-3, each with its own Bailian window) while the environment changes:
- API share of requests: 0 / 25 / 50 / 75%;
- chat and agent start rate: 1 / 2 / 4 new conversations per second
  (more conversations alive at once = more cache pressure);
- chat and agent think time: 1 / 5 / 20 s mean between turns;
- cache: 1365 / 5461 / 16384 blocks (16384 = 262,144 tokens).
Scaling every time by the same factor would leave the eviction order almost
unchanged, so start rate and think time are varied separately instead.

Raw rows go to OUT/adaptivity.csv; the summary and plot go to
m3-results/adaptivity/.

    python milestone3/adaptivity.py SHAREGPT.json AGENTBANK_DIR TRACE_B.jsonl OUT_DIR
"""
import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "milestone2"))
import offline  # noqa: E402
import prepare_task1 as p1  # noqa: E402
from prepare import prepare  # noqa: E402
from robustness import WINDOW_SPACING_S, build_mix  # noqa: E402

SEEDS = [1, 2, 3]
API_SHARES = [0.0, 0.25, 0.5, 0.75]
START_RATES = [1.0, 2.0, 4.0]
THINK_S = [1.0, 5.0, 20.0]
BLOCKS = [1365, 5461, 16384]
BASELINES = ["LRU", "FIFO", "LFU"]
POLICIES = [*BASELINES, "LeCaR3"]
RESULTS = HERE.parent / "m3-results" / "adaptivity"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sharegpt", type=Path)
    parser.add_argument("agentbank", type=Path)
    parser.add_argument("trace_b", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(p1.MODEL)
    context = p1.SETTINGS["context"]
    sharegpt = json.loads(args.sharegpt.read_text(encoding="utf-8"))
    agent_records = []
    for task in p1.AGENT_TASKS:
        agent_records += pq.read_table(args.agentbank / f"{task}.parquet").to_pylist()

    rows = []
    for seed in SEEDS:
        api = p1.api_trace(args.trace_b, context, offset_s=seed * WINDOW_SPACING_S)
        for start_rate in START_RATES:
            for think_s in THINK_S:
                chat = p1.rename(prepare(sharegpt, tokenizer, p1.SETTINGS["count"], seed,
                                         start_rate, 1 / think_s, context), "chat")
                agent = p1.rename(prepare(agent_records, tokenizer, p1.SETTINGS["count"], seed,
                                          start_rate, 1 / think_s, context), "agent")
                for share in API_SHARES:
                    conversations, _ = build_mix(chat, agent, api, share, seed)
                    for blocks in BLOCKS:
                        for policy in POLICIES:
                            result, _ = offline.run(conversations, blocks, policy)
                            rows.append({"seed": seed, "api_share": share,
                                         "start_rate": start_rate, "think_s": think_s,
                                         "blocks": blocks, "policy": policy,
                                         **offline.summarize(result)})
                print(f"seed {seed} start {start_rate}/s think {think_s} s done", flush=True)

    with (args.output / "adaptivity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    hit = {(r["seed"], r["api_share"], r["start_rate"], r["think_s"], r["blocks"], r["policy"]):
           r["mean_hit_fraction"] for r in rows}
    summary = []
    for share in API_SHARES:
        for start_rate in START_RATES:
            for think_s in THINK_S:
                for blocks in BLOCKS:
                    key = (share, start_rate, think_s, blocks)
                    vs_lru, vs_best, wins = [], [], 0
                    for seed in SEEDS:
                        value = hit[(seed, *key, "LeCaR3")]
                        best = max(hit[(seed, *key, b)] for b in BASELINES)
                        vs_lru.append(100 * (value / hit[(seed, *key, "LRU")] - 1))
                        vs_best.append(100 * (value / best - 1))
                        wins += value >= best - 1e-9
                    summary.append({
                        "api_share": share, "start_rate": start_rate, "think_s": think_s,
                        "blocks": blocks,
                        **{f"{p}_hit": round(mean(hit[(sd, *key, p)] for sd in SEEDS), 4)
                           for p in POLICIES},
                        "lecar3_vs_lru_pct": round(mean(vs_lru), 1),
                        "lecar3_vs_best_baseline_pct": round(mean(vs_best), 1),
                        "lecar3_vs_best_baseline_std": round(stdev(vs_best), 1),
                        "seeds_lecar3_at_least_best": wins,
                    })
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(THINK_S), len(BLOCKS), figsize=(4.5 * len(BLOCKS), 3.2 * len(THINK_S)),
                             layout="constrained", sharex=True, sharey=True)
    for i, think_s in enumerate(THINK_S):
        for j, blocks in enumerate(BLOCKS):
            ax = axes[i][j]
            for start_rate in START_RATES:
                part = [r for r in summary if r["think_s"] == think_s and r["blocks"] == blocks
                        and r["start_rate"] == start_rate]
                ax.errorbar([100 * r["api_share"] for r in part],
                            [r["lecar3_vs_best_baseline_pct"] for r in part],
                            yerr=[r["lecar3_vs_best_baseline_std"] for r in part],
                            capsize=3, marker="o", label=f"{start_rate:g} new conv/s")
            ax.axhline(0, color="gray", linewidth=0.8)
            ax.set(title=f"think {think_s:g} s, {blocks} blocks (offline)")
            if j == 0:
                ax.set_ylabel("LeCaR3 vs best of\nLRU/FIFO/LFU (%)")
            if i == len(THINK_S) - 1:
                ax.set_xlabel("API share of requests (%)")
    axes[0][-1].legend(fontsize=7)
    fig.savefig(RESULTS / "adaptivity.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
