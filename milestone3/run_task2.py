"""M3 Task 2: confirm the offline finalists on the engine.

Each mixed trace x cache size x policy. LRU and LFU are the baselines;
ONESHOT, FASTAGE, LECAR and LECAR3 are WorkloadEvictor policies (vllm/core/evictor.py).
Then compares with the offline simulator and writes m3-results/task2_engine/.

    python milestone3/run_task2.py runs/m3-task2
"""
import argparse
import asyncio
import csv
import json
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "milestone2"))
from analyze import measure  # noqa: E402
from run import run_case  # noqa: E402

MIXES = ["mix_balanced", "mix_full"]
CACHE_GIB = {0.25: 1365, 1.0: 5461}
POLICIES = {"LRU": "LRU", "LFU": "LFU", "ONESHOT": "OneShotAPIFirst",
            "FASTAGE": "FastAge32", "LECAR": "LeCaR",
            "LECAR3": "LeCaR3"}   # engine name -> offline name
RESULTS = HERE.parent / "m3-results"
FINDINGS = RESULTS / "task2_engine"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task2", type=Path)
    args = parser.parse_args()
    root = args.task2 / "engine"

    async def run():
        for mix in MIXES:
            trace = json.loads((args.task2 / f"{mix}-trace.json").read_text())
            for memory in CACHE_GIB:
                for policy in POLICIES:
                    path = root / f"{mix}_mem{memory}_{policy.lower()}"
                    if (path / "requests.json").exists():
                        continue
                    print(f"Running {path}", flush=True)
                    await run_case(path, trace, "multi", memory, 16, policy)

    asyncio.run(run())

    offline = {(r["trace"], int(r["blocks"]), r["policy"], r["scope"]): float(r["mean_hit_fraction"])
               for r in csv.DictReader((RESULTS / "task2" / "results.csv").open())}
    rows = []
    for mix in MIXES:
        for memory, blocks in CACHE_GIB.items():
            for policy, offline_name in POLICIES.items():
                path = root / f"{mix}_mem{memory}_{policy.lower()}"
                requests = json.loads((path / "requests.json").read_text())
                per_request, _, _, evictions = measure(
                    requests, map(json.loads, (path / "cache.jsonl").open()))
                for scope in ("all", "chat", "agent", "api"):
                    part = [r for r in per_request
                            if scope == "all" or r["request_id"].startswith(f"cmpl-{scope}-")]
                    rows.append({"trace": mix, "blocks": blocks, "policy": policy, "scope": scope,
                                 "requests": len(part),
                                 "engine_hit": round(mean(r["hit_fraction"] for r in part), 4),
                                 "offline_hit": offline[(mix, blocks, offline_name, scope)],
                                 "evictions": evictions})
    FINDINGS.mkdir(parents=True, exist_ok=True)
    with (FINDINGS / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [(m, b) for m in MIXES for b in CACHE_GIB.values()]
    scopes = ["all", "chat", "agent", "api"]
    width = 0.8 / len(POLICIES)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4),
                             layout="constrained", sharey=True)
    for ax, (mix, blocks) in zip(axes, panels):
        for i, policy in enumerate(POLICIES):
            values = {r["scope"]: r["engine_hit"] for r in rows
                      if r["trace"] == mix and r["blocks"] == blocks and r["policy"] == policy}
            ax.bar([k + (i - len(POLICIES) / 2 + 0.5) * width for k in range(len(scopes))],
                   [values[s] for s in scopes], width=width, label=policy)
        ax.set_xticks(range(len(scopes)), scopes)
        ax.set(title=f"{mix}, {blocks} blocks (engine)", ylim=(0, 1))
    axes[0].set_ylabel("Mean fraction of prompt prefill skipped")
    axes[-1].legend(fontsize=8)
    fig.savefig(FINDINGS / "policies_engine.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
