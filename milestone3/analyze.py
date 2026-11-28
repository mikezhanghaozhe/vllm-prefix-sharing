"""Analyze Milestone 3 runs with Milestone 2's measure().

    python milestone3/analyze.py OUT

Reads OUT/profile/*, OUT/task1/* and OUT/task2/* and writes the CSV
summaries, workload_params.json and the figures to OUT. A figure whose
inputs are missing is skipped.
"""
import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "milestone2"))
from analyze import measure  # noqa: E402

POLICIES = ["LRU", "FIFO", "LFU", "WORKLOAD"]


def workload(request_id):
    """'cmpl-chat@m2-12-3-0' -> 'chat' (the client's tag)."""
    return request_id.removeprefix("cmpl-").split("@", 1)[0]


def hit_rate(rows):
    """Fraction of all prompt tokens whose prefill was skipped."""
    return sum(r["cached_tokens"] for r in rows) / sum(r["prompt_tokens"] for r in rows)


def load_cases(directory):
    cases = []
    for path in sorted(directory.glob("*/requests.json")):
        path = path.parent
        if not (path / "cache.jsonl").exists():
            continue
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        requests = json.loads((path / "requests.json").read_text(encoding="utf-8"))
        with (path / "cache.jsonl").open(encoding="utf-8") as handle:
            per_request, per_block, gaps, evictions = measure(
                requests, map(json.loads, handle))
        for row in per_request:
            row["tag"] = workload(row["request_id"])
        cases.append(dict(config=config, requests=per_request, blocks=per_block,
                          gaps=[g["gap_s"] for g in gaps], evictions=evictions))
    return cases


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Profile: each workload alone in a near-unlimited cache.
    profile = load_cases(out / "profile")
    rows, params, gaps_of = [], {}, {}
    for case in profile:
        reqs = case["requests"]
        tag = reqs[0]["tag"]
        gaps = sorted(case["gaps"])
        reused = sum(b["hits"] > 0 for b in case["blocks"]) / len(case["blocks"])
        rows.append({
            "workload": tag, "requests": len(reqs),
            "prompt_tokens": sum(r["prompt_tokens"] for r in reqs),
            "footprint_blocks": len(case["blocks"]),
            "evictions": case["evictions"],
            "token_weighted_hit_rate": hit_rate(reqs),
            "mean_request_hit_fraction": mean(r["hit_fraction"] for r in reqs),
            "reuse_prob": reused,
            "reuse_gap_mean_s": mean(gaps) if gaps else None,
            "reuse_gap_median_s": median(gaps) if gaps else None,
            "reuse_gap_p90_s": gaps[int(0.9 * (len(gaps) - 1))] if gaps else None,
        })
        # The mean gap is the maximum-likelihood exponential fit.
        params[tag] = ({"reuse_prob": reused, "mean_reuse_s": mean(gaps)} if gaps
                       else {"reuse_prob": 0.0, "mean_reuse_s": 1.0})
        gaps_of[tag] = gaps
    if rows:
        write_csv(out / "workload_profile.csv", rows)
        (out / "workload_params.json").write_text(json.dumps(params, indent=2))
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        for tag, gaps in gaps_of.items():
            if gaps:
                values = [max(g, 1e-3) for g in gaps]
                ax.step([values[0], *values],
                        [j / len(values) for j in range(len(values) + 1)],
                        where="post", label=tag)
        ax.set_xscale("log")
        ax.set(xlabel="Reuse gap within residency (s)", ylabel="CDF", ylim=(0, 1.03))
        ax.legend()
        fig.savefig(out / "profile_reuse_gaps.png", dpi=180)
        plt.close(fig)

    # Task 1: each workload alone, one fixed cache size, per policy.
    task1 = load_cases(out / "task1")
    rows = [{"workload": c["requests"][0]["tag"], "policy": c["config"]["policy"],
             "memory_gib": c["config"]["memory_gib"],
             "token_weighted_hit_rate": hit_rate(c["requests"]),
             "mean_request_hit_fraction": mean(r["hit_fraction"] for r in c["requests"]),
             "evictions": c["evictions"]} for c in task1]
    if rows:
        tags = list(dict.fromkeys(r["workload"] for r in rows))
        for row in rows:
            best = max(r["token_weighted_hit_rate"] for r in rows
                       if r["workload"] == row["workload"])
            row["best"] = row["token_weighted_hit_rate"] == best
        write_csv(out / "task1_summary.csv", rows)
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for i, policy in enumerate(POLICIES[:3]):
            rate = {r["workload"]: r["token_weighted_hit_rate"] for r in rows
                    if r["policy"] == policy}
            ax.bar([j + (i - 1) * 0.27 for j, t in enumerate(tags) if t in rate],
                   [rate[t] for t in tags if t in rate], width=0.27, label=policy)
        ax.set_xticks(range(len(tags)), tags)
        ax.set(ylabel="Token-weighted hit rate", ylim=(0, 1))
        ax.legend()
        fig.savefig(out / "task1_policies.png", dpi=180)
        plt.close(fig)

    # Task 2: the mixed workload, per cache size and policy.
    task2 = load_cases(out / "task2")
    rows = []
    for c in task2:
        row = {"memory_gib": c["config"]["memory_gib"], "policy": c["config"]["policy"],
               "token_weighted_hit_rate": hit_rate(c["requests"]),
               "mean_request_hit_fraction": mean(r["hit_fraction"] for r in c["requests"]),
               "evictions": c["evictions"]}
        for tag in sorted({r["tag"] for r in c["requests"]}):
            row[f"hit_rate_{tag}"] = hit_rate([r for r in c["requests"] if r["tag"] == tag])
        rows.append(row)
    if rows:
        rows.sort(key=lambda r: (r["memory_gib"], POLICIES.index(r["policy"])))
        write_csv(out / "task2_summary.csv", rows)
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        for policy in POLICIES:
            points = [(r["memory_gib"], r["token_weighted_hit_rate"]) for r in rows
                      if r["policy"] == policy]
            if points:
                ax.plot(*zip(*points), marker="o", label=policy)
        ax.set(xlabel="KV cache memory (GiB)", ylabel="Token-weighted hit rate")
        ax.legend()
        fig.savefig(out / "task2_policies.png", dpi=180)
        plt.close(fig)
        smallest = [r for r in rows if r["memory_gib"] == rows[0]["memory_gib"]]
        tags = [k.removeprefix("hit_rate_") for k in smallest[0] if k.startswith("hit_rate_")]
        fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
        width = 0.8 / len(smallest)
        for i, row in enumerate(smallest):
            ax.bar([j + (i - (len(smallest) - 1) / 2) * width for j in range(len(tags))],
                   [row[f"hit_rate_{t}"] for t in tags], width=width, label=row["policy"])
        ax.set_xticks(range(len(tags)), tags)
        ax.set(ylabel="Token-weighted hit rate", ylim=(0, 1),
               title=f"Mixed workload, {rows[0]['memory_gib']:g} GiB")
        ax.legend()
        fig.savefig(out / "task2_by_workload.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
