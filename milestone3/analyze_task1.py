"""M3 Task 1: hit rates per workload and policy, plus each workload's reuse
pattern (the quantities Task 2 asks about).

    python milestone3/analyze_task1.py runs/m3-task1
"""
import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean, median, quantiles

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "milestone2"))
from analyze import measure, write_csv  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    summary, reuse, profiles = [], [], {}
    for config_path in sorted(args.output.glob("*/config.json")):
        path = config_path.parent
        config = json.loads(config_path.read_text(encoding="utf-8"))
        requests = json.loads((path / "requests.json").read_text(encoding="utf-8"))
        with (path / "cache.jsonl").open(encoding="utf-8") as handle:
            per_request, per_block, gaps, evictions = measure(requests, map(json.loads, handle))
        workload = path.name.split("_mem")[0]
        summary.append({
            "workload": workload, "memory_gib": config["memory_gib"],
            "policy": config["policy"], "requests": len(per_request),
            "evictions": evictions,
            "mean_request_hit_fraction": mean(r["hit_fraction"] for r in per_request),
            "token_weighted_hit_rate": (sum(r["cached_tokens"] for r in per_request)
                                        / sum(r["prompt_tokens"] for r in per_request)),
        })
        # Reuse pattern from the largest cache with LRU (fewest evictions).
        if config["policy"] == "LRU" and config["memory_gib"] == max(
                json.loads(p.read_text())["memory_gib"]
                for p in args.output.glob(f"{workload}_mem*/config.json")):
            values = [g["gap_s"] for g in gaps]
            profiles[workload] = (values, [b["hits"] for b in per_block],
                                  [r["hit_fraction"] for r in per_request])
            reused = [b["hits"] for b in per_block if b["hits"] > 0]
            reuse.append({
                "workload": workload, "memory_gib": config["memory_gib"],
                "requests": len(per_request),
                "mean_prompt_tokens": mean(r["prompt_tokens"] for r in per_request),
                "blocks": len(per_block),
                "share_of_blocks_reused": len(reused) / len(per_block),
                "mean_hits_per_reused_block": mean(reused) if reused else 0,
                "median_reuse_gap_s": median(values) if values else None,
                "p90_reuse_gap_s": quantiles(values, n=10)[-1] if len(values) > 1 else None,
            })

    write_csv(args.output / "summary.csv", list(summary[0]), summary)
    write_csv(args.output / "reuse_by_workload.csv", list(reuse[0]), reuse)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sizes = sorted({row["memory_gib"] for row in summary})
    workloads = sorted({row["workload"] for row in summary})
    fig, axes = plt.subplots(1, len(sizes), figsize=(5.5 * len(sizes), 4),
                             layout="constrained", squeeze=False)
    for ax, size in zip(axes[0], sizes):
        for i, policy in enumerate(("LRU", "FIFO", "LFU")):
            rows = {r["workload"]: r for r in summary
                    if r["memory_gib"] == size and r["policy"] == policy}
            ax.bar([w + (i - 1) * 0.27 for w in range(len(workloads))],
                   [rows[w]["mean_request_hit_fraction"] if w in rows else 0
                    for w in workloads], width=0.27, label=policy)
        ax.set_xticks(range(len(workloads)), workloads)
        ax.set(title=f"{size:g} GiB KV cache", ylim=(0, 1),
               ylabel="Mean fraction of prompt prefill skipped")
        ax.legend()
    fig.savefig(args.output / "task1_policies.png", dpi=180)
    plt.close(fig)

    # Reuse profile per workload (largest cache, LRU): the spec's "reusing
    # time interval" and "reusing portion".
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    for workload in sorted(profiles):
        gaps_s, hits, fractions = profiles[workload]
        reused = sorted(h for h in hits if h > 0)
        for ax, values, label in (
                (axes[0], sorted(g for g in gaps_s if g > 0), workload),
                (axes[1], reused, f"{workload} ({len(reused) / len(hits):.0%} of blocks reused)"),
                (axes[2], sorted(fractions), workload)):
            ax.plot(values, [(k + 1) / len(values) for k in range(len(values))], label=label)
    axes[0].set(title="When blocks are reused", xlabel="Reuse gap (s)", xscale="log")
    axes[1].set(title="How often a reused block is reused",
                xlabel="Hits per reused block", xscale="log")
    axes[2].set(title="How much of each request hits",
                xlabel="Fraction of prompt prefill skipped")
    for ax in axes:
        ax.set(ylabel="CDF", ylim=(0, 1.01))
        ax.legend(fontsize=8)
    fig.savefig(args.output / "reuse_by_workload.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
