"""M3 Task 2: do the finalists' gains hold on data they were not designed on?

The policies were designed on one sample (seed 42, Bailian's first 120 s) and
two mixes. Here they are frozen (no parameter changes) and replayed offline on
held-out samples:
- seeds 1-5: different chat and agent conversations and Poisson timing;
- Bailian windows starting at 1200, 2400, ..., 6000 s (one per seed);
- API share of requests 0%, 25%, 50%, 75% (API requests randomly subsampled,
  timestamps kept);
- cache sizes 1365 and 5461 (as before) and 2730 (never used in design).

Raw rows go to OUT/robustness.csv; the summary table and plot go to
m3-results/robustness/.

    python milestone3/robustness.py SHAREGPT.json AGENTBANK_DIR TRACE_B.jsonl OUT_DIR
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
BLOCKS = [1365, 2730, 5461]
BASELINES = ["LRU", "FIFO", "LFU"]
POLICIES = [*BASELINES, "LeCaR", "OneShotAPIFirst", "FastAge32", "LeCaR3", "Belady"]
FINDINGS = HERE.parent / "m3-results" / "robustness"


def build_mix(chat, agent, api, share, seed):
    """chat + agent + a random subset of api, so api is `share` of requests."""
    others = chat + agent
    n_other = sum(len(c["turns"]) for c in others)
    n_api = min(len(api), round(share / (1 - share) * n_other))
    picked = sorted(random.Random(seed).sample(range(len(api)), n_api))
    return others + [api[i] for i in picked], n_api / (n_api + n_other)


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
    s = p1.SETTINGS
    sharegpt = json.loads(args.sharegpt.read_text(encoding="utf-8"))
    agent_records = []
    for task in p1.AGENT_TASKS:
        agent_records += pq.read_table(args.agentbank / f"{task}.parquet").to_pylist()

    rows = []
    for seed in SEEDS:
        chat = p1.rename(prepare(sharegpt, tokenizer, s["count"], seed, s["start_rate"],
                                 s["think_rate"], s["context"]), "chat")
        agent = p1.rename(prepare(agent_records, tokenizer, s["count"], seed,
                                  s["start_rate"], s["think_rate"], s["context"]), "agent")
        api = p1.api_trace(args.trace_b, s["context"], offset_s=seed * WINDOW_SPACING_S)
        for share in API_SHARES:
            conversations, actual = build_mix(chat, agent, api, share, seed)
            for blocks in BLOCKS:
                for policy in POLICIES:
                    result, _ = offline.run(conversations, blocks, policy)
                    rows.append({"seed": seed, "api_share": share,
                                 "actual_api_share": round(actual, 3), "blocks": blocks,
                                 "policy": policy,
                                 **offline.summarize(result)})
                print(f"seed {seed} share {share} done", flush=True)

    with (args.output / "robustness.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Per (seed, share, blocks): gain over LRU and over the best of LRU/FIFO/LFU.
    hit = {(r["seed"], r["api_share"], r["blocks"], r["policy"]): r["mean_hit_fraction"]
           for r in rows}
    summary = []
    for share in API_SHARES:
        for blocks in BLOCKS:
            for policy in POLICIES:
                vs_lru, vs_best, wins = [], [], 0
                for seed in SEEDS:
                    value = hit[seed, share, blocks, policy]
                    lru = hit[seed, share, blocks, "LRU"]
                    best = max(hit[seed, share, blocks, b] for b in BASELINES)
                    vs_lru.append(100 * (value / lru - 1))
                    vs_best.append(100 * (value / best - 1))
                    wins += value > best + 1e-9
                summary.append({
                    "api_share": share, "blocks": blocks, "policy": policy,
                    "mean_hit_fraction": round(mean(hit[sd, share, blocks, policy]
                                                    for sd in SEEDS), 4),
                    "gain_vs_lru_pct": round(mean(vs_lru), 1),
                    "gain_vs_lru_std": round(stdev(vs_lru), 1),
                    "gain_vs_best_baseline_pct": round(mean(vs_best), 1),
                    "gain_vs_best_baseline_std": round(stdev(vs_best), 1),
                    "seeds_beating_best_baseline": wins,
                })
    FINDINGS.mkdir(parents=True, exist_ok=True)
    with (FINDINGS / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(BLOCKS), figsize=(4.5 * len(BLOCKS), 7),
                             layout="constrained", sharex=True)
    for col, blocks in enumerate(BLOCKS):
        for row, (key, label) in enumerate((("gain_vs_lru", "Gain over LRU (%)"),
                                            ("gain_vs_best_baseline", "Gain over best of LRU/FIFO/LFU (%)"))):
            ax = axes[row][col]
            for policy in POLICIES:
                if policy == "LRU" or (row == 1 and policy in BASELINES):
                    continue
                part = [r for r in summary if r["blocks"] == blocks and r["policy"] == policy]
                ax.errorbar([100 * r["api_share"] for r in part],
                            [r[f"{key}_pct"] for r in part],
                            yerr=[r[f"{key}_std"] for r in part], capsize=3, marker="o",
                            label=policy, color=f"C{POLICIES.index(policy)}",
                            linestyle="--" if policy == "Belady" else "-")
            ax.axhline(0, color="gray", linewidth=0.8)
            ax.set(title=f"{blocks} blocks (offline)", ylabel=label if col == 0 else None)
            if row == 1:
                ax.set_xlabel("API share of requests (%)")
    axes[0][-1].legend(fontsize=7)
    fig.savefig(FINDINGS / "robustness.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
