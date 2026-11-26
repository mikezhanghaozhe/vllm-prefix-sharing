"""Validate cache logs, export measurements, and plot Milestone 2 results."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def measure(requests, events):
    by_request = {row["request_id"]: row for row in requests}
    blocks = {}
    resident = {}
    per_request = []
    gaps = []
    evictions = 0
    for event in events:
        kind = event["event"]
        if kind == "admit":
            block_hash = event["block_hash"]
            block = blocks.setdefault(block_hash, {"hits": 0, "last_hit": None})
            block["last_hit"] = None
            resident[event["block_id"]] = block_hash
        elif kind == "evict":
            evictions += 1
            block_hash = resident.pop(event["block_id"])
            if block_hash != event["block_hash"]:
                raise ValueError("Eviction disagrees with resident cache log")
        elif kind == "prefill":
            request = by_request.pop(event["request_id"])
            hits = event["hits"]
            cached = event["block_size"] * len(hits)
            prompt = event["prompt_tokens"]
            if cached > prompt:
                raise ValueError(f"Invalid cached-token count for {request['request_id']}")
            # Even on a full hit, vLLM recomputes the final prompt token.
            cached = min(cached, prompt - 1)
            per_request.append(dict(request, prompt_tokens=prompt, cached_tokens=cached,
                                    hit_fraction=cached / prompt))
            for block_id, block_hash in hits:
                if resident.get(block_id) != block_hash:
                    raise ValueError(f"Hit on an unknown block for {request['request_id']}")
                block = blocks[block_hash]
                now = event["time_s"]
                if block["last_hit"] is not None:
                    gaps.append({"block_hash": block_hash,
                                 "request_id": request["request_id"],
                                 "gap_s": now - block["last_hit"]})
                block["hits"] += 1
                block["last_hit"] = now
    if by_request:
        raise ValueError(f"Missing prefills for {len(by_request)} requests")
    per_block = [{"block_hash": block_hash, "hits": block["hits"]}
                 for block_hash, block in blocks.items()]
    return per_request, per_block, gaps, evictions


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(output, summaries, baseline):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    metrics = [("hit_fraction", "Fraction of prompt prefill skipped"),
               ("hits", "Hits per distinct cache block"),
               ("gap_s", "Reuse gap within residency (s)")]
    for i, (field, label) in enumerate(metrics):
        ax = axes[i]
        for workload, tables in baseline.items():
            values = sorted(row[field] for row in tables[i])
            if values:
                ax.step([values[0], *values],
                        [j / len(values) for j in range(len(values) + 1)],
                        where="post", label=workload)
        ax.set(xlabel=label, ylabel="CDF", ylim=(0, 1.03))
        if ax.lines:
            ax.legend()
        else:
            ax.text(0.5, 0.5, "No observations", transform=ax.transAxes, ha="center")
    fig.savefig(output / "baseline_cdfs.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    cases = list(dict.fromkeys(row["case"] for row in summaries))
    for workload, offset in (("single", -0.19), ("multi", 0.19)):
        rows = {row["case"]: row for row in summaries if row["workload"] == workload}
        positions = [i for i, case in enumerate(cases) if case in rows]
        ax.bar([i + offset for i in positions],
               [rows[cases[i]]["mean_request_hit_fraction"] for i in positions],
               label=workload, width=0.38)
    ax.set_xticks(range(len(cases)), cases, rotation=30, ha="right")
    ax.set(ylabel="Mean fraction of prompt prefill skipped", ylim=(0, 1))
    ax.legend()
    fig.savefig(output / "cache_sweeps.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summaries = []
    baseline = {}
    for config_path in sorted(args.output.glob("*/config.json")):
        path = config_path.parent
        try:
            requests = json.loads((path / "requests.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            print(f"Skipping {path.name} (missing or incomplete requests.json)")
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        with (path / "cache.jsonl").open(encoding="utf-8") as handle:
            try:
                per_request, per_block, gaps, evictions = measure(requests, map(json.loads, handle))
            except (KeyError, ValueError) as error:
                print(f"Skipping {path.name} (invalid cache log: {error})")
                continue
        write_csv(path / "request_metrics.csv", list(per_request[0]), per_request)
        write_csv(path / "block_metrics.csv", ["block_hash", "hits"], per_block)
        write_csv(path / "reuse_gaps.csv", ["block_hash", "request_id", "gap_s"], gaps)
        case, workload = path.name.rsplit("_", 1)
        if case == "baseline":
            baseline[workload] = (per_request, per_block, gaps)
        summaries.append({
            "case": case, "workload": workload, "requests": len(per_request),
            "memory_gib": config["memory_gib"], "block_size": config["block_size"],
            "policy": config["policy"], "evictions": evictions,
            "reuse_gap_samples": len(gaps),
            "mean_request_hit_fraction": mean(row["hit_fraction"] for row in per_request),
        })
    if not summaries:
        parser.error("No completed experiment cases found")
    write_csv(args.output / "summary.csv", list(summaries[0]), summaries)
    plot(args.output, summaries, baseline)


if __name__ == "__main__":
    main()
