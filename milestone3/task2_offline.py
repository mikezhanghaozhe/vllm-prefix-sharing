"""M3 Task 2: compare eviction policies offline on the single and mixed traces.

Raw per-policy results go to runs/m3-task2/offline/<policy>.csv (gitignored).
The final table and three figures go to m3-results/task2/.

    python milestone3/task2_offline.py runs/m3-task1 runs/m3-task2
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offline  # noqa: E402

POLICIES = ["LRU", "FIFO", "LFU",                       # baselines
            "ProtectReused", "APIFirst", "OneShotAPIFirst",   # hand rule and its two halves
            "FastAge8", "FastAge32", "FastAge128",           # grace period, k = 8 / 32 / 128
            "LeCaR", "LeCaR3",                               # learned: without / with the tag
            "Belady"]                                        # upper bound
REFERENCE = ["LRU", "LFU", "Belady"]   # drawn in every figure
FIGURES = {"policies_handrule.png": ["ProtectReused", "APIFirst", "OneShotAPIFirst"],
           "policies_fastage.png": ["FastAge8", "FastAge32", "FastAge128"],
           "policies_learned.png": ["LeCaR", "LeCaR3"]}
BLOCKS = [1365, 5461]   # 0.25 GiB and 1 GiB at block size 16
FINDINGS = Path(__file__).resolve().parent.parent / "m3-results" / "task2"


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
    scopes = ["all", "chat", "agent", "api"]
    for filename, group in FIGURES.items():
        shown = REFERENCE[:2] + group + REFERENCE[2:]
        fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4),
                                 layout="constrained", sharey=True)
        width = 0.8 / len(shown)
        for ax, (trace, blocks) in zip(axes, panels):
            for i, policy in enumerate(shown):
                values = {r["scope"]: r["mean_hit_fraction"] for r in table
                          if r["trace"] == trace and r["blocks"] == blocks and r["policy"] == policy}
                belady = policy == "Belady"
                ax.bar([k + (i - len(shown) / 2 + 0.5) * width for k in range(len(scopes))],
                       [values[s] for s in scopes], width=width, label=policy,
                       color="white" if belady else f"C{POLICIES.index(policy)}",
                       hatch="//" if belady else None, edgecolor="black" if belady else None)
            ax.set_xticks(range(len(scopes)), scopes)
            ax.set(title=f"{trace}, {blocks} blocks (offline)", ylim=(0, 1))
        axes[0].set_ylabel("Mean fraction of prompt prefill skipped")
        axes[-1].legend(fontsize=7)
        fig.savefig(FINDINGS / filename, dpi=180)
        plt.close(fig)

if __name__ == "__main__":
    main()
