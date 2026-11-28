"""M3 Task 2: compare eviction policies offline on the single and mixed traces.

Raw per-policy results go to m3-results-task2/offline/<policy>.csv (gitignored).
The final table and plot go to milestone3/findings/task2/.

    python milestone3/task2_offline.py m3-results-task1 m3-results-task2
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offline  # noqa: E402

POLICIES = ["LRU", "FIFO", "LFU", "ProtectReused", "APIFirst", "OneShotAPIFirst",
            "ClassOdds", "ClassOddsTiming", "LeCaR", "Grace0.5", "Grace1", "Grace2",
            "NormalizedIdle", "SharedFirst", "EqualQuota", "ARC", "LeCaR3",
            "FastAge8", "FastAge32", "FastAge128", "Belady"]
PLOT = ["LRU", "LFU", "OneShotAPIFirst", "FastAge32", "LeCaR", "LeCaR3", "Belady"]
BLOCKS = [1365, 5461]   # 0.25 GiB and 1 GiB at block size 16
FINDINGS = Path(__file__).resolve().parent / "findings" / "task2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task1", type=Path, help="Folder with chat/agent/api traces")
    parser.add_argument("task2", type=Path, help="Folder with mix traces; results go here")
    args = parser.parse_args()
    traces = {w: args.task1 / f"{w}-trace.json" for w in ("chat", "agent", "api")}
    traces.update({m: args.task2 / f"{m}-trace.json" for m in ("mix_balanced", "mix_full")})
    traces = {name: json.loads(path.read_text())["conversations"] for name, path in traces.items()}

    fields = ["trace", "blocks", "policy", "scope", "requests", "mean_hit_fraction",
              "token_hit_rate", "evictions"]
    raw = args.task2 / "offline"
    raw.mkdir(parents=True, exist_ok=True)
    table = []
    for policy in POLICIES:
        rows_out = []
        for name, conversations in traces.items():
            for blocks in BLOCKS:
                rows, cache = offline.run(conversations, blocks, policy)
                scopes = {"all": rows}
                if name.startswith("mix"):
                    for w in ("chat", "agent", "api"):
                        scopes[w] = [r for r in rows if r["workload"] == w]
                for scope, part in scopes.items():
                    rows_out.append({"trace": name, "blocks": blocks, "policy": policy,
                                     "scope": scope, **offline.summarize(part),
                                     "evictions": cache.evictions})
        with (raw / f"{policy}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows_out)
        table += rows_out
        print("done", policy, flush=True)

    FINDINGS.mkdir(parents=True, exist_ok=True)
    with (FINDINGS / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({**r, "mean_hit_fraction": round(r["mean_hit_fraction"], 4),
                     "token_hit_rate": round(r["token_hit_rate"], 4)} for r in table)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [(t, b) for t in ("mix_balanced", "mix_full") for b in BLOCKS]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4),
                             layout="constrained", sharey=True)
    scopes = ["all", "chat", "agent", "api"]
    width = 0.8 / len(PLOT)
    for ax, (trace, blocks) in zip(axes, panels):
        for i, policy in enumerate(PLOT):
            values = {r["scope"]: r["mean_hit_fraction"] for r in table
                      if r["trace"] == trace and r["blocks"] == blocks and r["policy"] == policy}
            ax.bar([k + (i - len(PLOT) / 2 + 0.5) * width for k in range(len(scopes))],
                   [values[s] for s in scopes], width=width, label=policy,
                   hatch="//" if policy == "Belady" else None,
                   color="white" if policy == "Belady" else None, edgecolor="black" if policy == "Belady" else None)
        ax.set_xticks(range(len(scopes)), scopes)
        ax.set(title=f"{trace}, {blocks} blocks", ylim=(0, 1))
    axes[0].set_ylabel("Mean fraction of prompt prefill skipped")
    axes[-1].legend(fontsize=7)
    fig.savefig(FINDINGS / "policies.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
