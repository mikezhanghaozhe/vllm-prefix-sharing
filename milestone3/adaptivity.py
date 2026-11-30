"""M3 stress test: does LeCaR3 hold up beyond the setup it was designed in?
(offline)

LeCaR3 is frozen (no parameter changes) and compared with LRU, FIFO, LFU and
plain LeCaR on held-out data, across environments:
- held-out samples: seeds 1-5 for chat and agent (other conversations and
  Poisson timing), each with its own Bailian window (1200, 2400, ... 6000 s);
  the policies were designed on seed 42 and the first 120 s;
- API share of requests: 0 / 25 / 50 / 75% (API rows randomly subsampled,
  timestamps kept);
- chat and agent start rate: 1 / 2 / 4 new conversations per second;
- think time (chat, agent): 1/1, 5/5, 20/20 s, and 5/0.5 s (an agent whose
  environment answers fast);
- cache: 1365 / 5461 / 16384 blocks (16384 = 262,144 tokens).
Scaling every time by one factor barely changes the eviction order, so start
rate and think time are varied separately.

Also re-checks Milestone 2's timing assumption: chat alone (seed 42) with
other start rates and think times, LRU/FIFO/LFU.

Raw rows go to OUT/; summaries and the plot go to m3-results/adaptivity/.

    python milestone3/adaptivity.py SHAREGPT.json AGENTBANK_DIR TRACE_B.jsonl OUT_DIR
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "milestone2"))
import offline  # noqa: E402
import prepare_task1 as p1  # noqa: E402
from prepare import prepare  # noqa: E402

SEEDS = [1, 2, 3, 4, 5]
WINDOW_SPACING_S = 1200
API_SHARES = [0.0, 0.25, 0.5, 0.75]
START_RATES = [1.0, 2.0, 4.0]
THINK_S = [(1.0, 1.0), (5.0, 5.0), (20.0, 20.0), (5.0, 0.5)]   # (chat, agent)
BLOCKS = [1365, 5461, 16384]
BASELINES = ["LRU", "FIFO", "LFU"]
POLICIES = [*BASELINES, "LeCaR", "LeCaR3"]
M2_TIMINGS = [(2.0, 5.0), (2.0, 0.5), (2.0, 20.0), (0.5, 5.0), (8.0, 5.0)]  # (start rate, think s)
M2_BLOCKS = [682, 1365, 5461]
RESULTS = HERE.parent / "m3-results" / "adaptivity"


def build_mix(chat, agent, api, share, seed):
    """chat + agent + a random subset of api, so api is `share` of requests."""
    others = chat + agent
    n_other = sum(len(c["turns"]) for c in others)
    n_api = min(len(api), round(share / (1 - share) * n_other))
    picked = sorted(random.Random(seed).sample(range(len(api)), n_api))
    return others + [api[i] for i in picked]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def m2_chat_check(sharegpt, tokenizer):
    """Milestone 2: chat alone with other sending times."""
    rows = []
    for start_rate, think_s in M2_TIMINGS:
        chat = prepare(sharegpt, tokenizer, p1.SETTINGS["count"], p1.SETTINGS["seed"],
                       start_rate, 1 / think_s, p1.SETTINGS["context"])
        for blocks in M2_BLOCKS:
            row = {"start_rate": start_rate, "think_s": think_s, "blocks": blocks}
            for policy in BASELINES:
                row[policy] = round(offline.summarize(
                    offline.run(chat, blocks, policy)[0])["mean_hit_fraction"], 4)
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sharegpt", type=Path)
    parser.add_argument("agentbank", type=Path)
    parser.add_argument("trace_b", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(p1.MODEL)
    count, context = p1.SETTINGS["count"], p1.SETTINGS["context"]
    sharegpt = json.loads(args.sharegpt.read_text(encoding="utf-8"))
    agent_records = []
    for task in p1.AGENT_TASKS:
        agent_records += pq.read_table(args.agentbank / f"{task}.parquet").to_pylist()

    write_csv(RESULTS / "m2_chat_timing.csv", m2_chat_check(sharegpt, tokenizer))

    rows = []
    for seed in SEEDS:
        api = p1.api_trace(args.trace_b, context, offset_s=seed * WINDOW_SPACING_S)
        for start_rate in START_RATES:
            for chat_think, agent_think in THINK_S:
                chat = p1.rename(prepare(sharegpt, tokenizer, count, seed, start_rate,
                                         1 / chat_think, context), "chat")
                agent = p1.rename(prepare(agent_records, tokenizer, count, seed, start_rate,
                                          1 / agent_think, context), "agent")
                for share in API_SHARES:
                    conversations = build_mix(chat, agent, api, share, seed)
                    for blocks in BLOCKS:
                        for policy in POLICIES:
                            result, _ = offline.run(conversations, blocks, policy)
                            rows.append({"seed": seed, "api_share": share,
                                         "start_rate": start_rate, "chat_think_s": chat_think,
                                         "agent_think_s": agent_think, "blocks": blocks,
                                         "policy": policy, **offline.summarize(result)})
                print(f"seed {seed} start {start_rate}/s think {chat_think}/{agent_think} s done",
                      flush=True)
    write_csv(args.output / "adaptivity.csv", rows)
    summarize(rows)


def summarize(rows):
    """One row per environment (means over the 5 held-out samples), and the figure."""
    hit = {(r["seed"], r["api_share"], r["start_rate"], r["chat_think_s"], r["agent_think_s"],
            r["blocks"], r["policy"]): r["mean_hit_fraction"] for r in rows}
    summary = []
    for share in API_SHARES:
        for start_rate in START_RATES:
            for chat_think, agent_think in THINK_S:
                for blocks in BLOCKS:
                    env = (share, start_rate, chat_think, agent_think, blocks)
                    gain = {"LRU": [], "best": [], "LeCaR": []}   # relative, %
                    pts = {"LRU": [], "best": [], "LeCaR": []}    # absolute, points
                    wins = 0
                    for seed in SEEDS:
                        value = hit[(seed, *env, "LeCaR3")]
                        best = max(hit[(seed, *env, b)] for b in BASELINES)
                        other = {"LRU": hit[(seed, *env, "LRU")], "best": best,
                                 "LeCaR": hit[(seed, *env, "LeCaR")]}
                        for k, v in other.items():
                            gain[k].append(100 * (value / v - 1))
                            pts[k].append(100 * (value - v))
                        wins += value >= best - 1e-9
                    summary.append({
                        "api_share": share, "start_rate": start_rate,
                        "chat_think_s": chat_think, "agent_think_s": agent_think,
                        "blocks": blocks,
                        **{f"{p}_hit": round(mean(hit[(sd, *env, p)] for sd in SEEDS), 4)
                           for p in POLICIES},
                        "lecar3_vs_lru_pct": round(mean(gain["LRU"]), 1),
                        "lecar3_vs_lru_pts": round(mean(pts["LRU"]), 2),
                        "lecar3_vs_best_baseline_pct": round(mean(gain["best"]), 1),
                        "lecar3_vs_best_baseline_std": round(stdev(gain["best"]), 1),
                        "lecar3_vs_best_baseline_pts": round(mean(pts["best"]), 2),
                        "lecar3_vs_best_baseline_pts_std": round(stdev(pts["best"]), 2),
                        "lecar3_vs_lecar_pct": round(mean(gain["LeCaR"]), 1),
                        "lecar3_vs_lecar_pts": round(mean(pts["LeCaR"]), 2),
                        "seeds_lecar3_at_least_best_baseline": wins,
                    })
    write_csv(RESULTS / "summary.csv", summary)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(THINK_S), len(BLOCKS),
                             figsize=(4.5 * len(BLOCKS), 3.0 * len(THINK_S)),
                             layout="constrained", sharex=True, sharey=True)
    for i, (chat_think, agent_think) in enumerate(THINK_S):
        for j, blocks in enumerate(BLOCKS):
            ax = axes[i][j]
            for start_rate in START_RATES:
                part = [r for r in summary if r["chat_think_s"] == chat_think
                        and r["agent_think_s"] == agent_think and r["blocks"] == blocks
                        and r["start_rate"] == start_rate]
                ax.errorbar([100 * r["api_share"] for r in part],
                            [r["lecar3_vs_best_baseline_pts"] for r in part],
                            yerr=[r["lecar3_vs_best_baseline_pts_std"] for r in part],
                            capsize=3, marker="o", label=f"{start_rate:g} new conv/s")
            ax.axhline(0, color="gray", linewidth=0.8)
            ax.set_title(f"think chat {chat_think:g} s / agent {agent_think:g} s, "
                         f"{blocks} blocks (offline)", fontsize=9)
            if j == 0:
                ax.set_ylabel("LeCaR3 − best of\nLRU/FIFO/LFU (points)")
            if i == len(THINK_S) - 1:
                ax.set_xlabel("API share of requests (%)")
    axes[0][-1].legend(fontsize=7)
    fig.savefig(RESULTS / "adaptivity.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
