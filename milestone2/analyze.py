"""Validate cache logs, export measurements, and plot Milestone 2 results."""

import argparse
import csv
import json
import re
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
            # The first reuse gap is measured from when the block was cached.
            block["last_hit"] = event["time_s"]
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

    if baseline:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
        metrics = [("hit_fraction", "Fraction of prompt prefill skipped"),
                   ("hits", "Hits per distinct cache block (symlog)"),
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
            if field == "hits":
                # Many blocks have 0 hits and a few have hundreds. Hit counts
                # are never negative, so start the axis just below 0.
                ax.set_xscale("symlog", linthresh=1)
                ax.set_xlim(left=-0.3)
            if ax.lines:
                ax.legend()
            else:
                ax.text(0.5, 0.5, "No observations", transform=ax.transAxes, ha="center")
        fig.savefig(output / "baseline_cdfs.png", dpi=180)
        plt.close(fig)

    # Cache size sweep: block size 16, one line per policy.
    sweep = [row for row in summaries
             if row["block_size"] == 16 and row["num_gpu_blocks"] is not None]
    if len({row["num_gpu_blocks"] for row in sweep}) > 1:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        for ax, workload in zip(axes, ("single", "multi")):
            values = []
            for policy, marker, style in (("LRU", "o", "-"), ("FIFO", "s", "--"),
                                          ("LFU", "^", ":")):
                points = sorted((row["num_gpu_blocks"], row["mean_request_hit_fraction"])
                                for row in sweep
                                if row["workload"] == workload and row["policy"] == policy)
                if points:
                    ax.plot(*zip(*points), marker=marker, linestyle=style, label=policy)
                    values += [value for _, value in points]
            ax.set_xscale("log", base=2)
            # Tick each measured cache size instead of powers of two.
            sizes = sorted({row["num_gpu_blocks"] for row in sweep})
            ax.set_xticks(sizes, [f"{size:,}" for size in sizes], rotation=45)
            ax.minorticks_off()
            ax.set(title=workload, xlabel="KV cache size (blocks)",
                   ylabel="Mean fraction of prompt prefill skipped", ylim=(0, 1))
            if values:
                # Zoom to the data so the policy lines separate.
                ax.set_ylim(max(0, min(values) - 0.05), min(1, max(values) + 0.05))
                ax.grid(alpha=0.3)
            if ax.lines:
                ax.legend()
        fig.savefig(output / "cache_size_sweep.png", dpi=180)
        plt.close(fig)

    # Block size sweep: 8 GiB, LRU (block_8, baseline, block_32).
    sizes = [row for row in summaries
             if row["memory_gib"] == 8.0 and row["policy"] == "LRU"]
    if len({row["block_size"] for row in sizes}) > 1:
        fig, ax = plt.subplots(figsize=(5.5, 4), layout="constrained")
        for workload in ("single", "multi"):
            points = sorted((row["block_size"], row["mean_request_hit_fraction"])
                            for row in sizes if row["workload"] == workload)
            if points:
                ax.plot(*zip(*points), marker="o", label=workload)
        ax.set_xticks(sorted({row["block_size"] for row in sizes}))
        ax.set(xlabel="Block size (tokens)",
               ylabel="Mean fraction of prompt prefill skipped", ylim=(0, 1))
        ax.legend()
        fig.savefig(output / "block_size.png", dpi=180)
        plt.close(fig)

    # Hit fraction by turn for the multi-turn baseline.
    if "multi" in baseline:
        by_turn = {}
        for row in baseline["multi"][0]:
            by_turn.setdefault(row["turn"], []).append(row["hit_fraction"])
        turns = sorted(turn for turn, values in by_turn.items() if len(values) >= 5)
        if turns:
            fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
            means = [mean(by_turn[turn]) for turn in turns]
            ax.plot([turn + 1 for turn in turns], means, marker="o")
            for turn, value in zip(turns, means):
                ax.annotate(f"n={len(by_turn[turn])}", (turn + 1, value),
                            textcoords="offset points", xytext=(0, 6),
                            ha="center", fontsize=8)
            ax.set_xticks([turn + 1 for turn in turns])
            ax.set(xlabel="Turn number", ylabel="Mean fraction of prompt prefill skipped",
                   ylim=(0, 1.08))
            fig.savefig(output / "hit_by_turn.png", dpi=180)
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
        log = path / "server.log"
        blocks = re.findall(r"# GPU blocks: (\d+)",
                            log.read_text(encoding="utf-8", errors="replace")
                            if log.exists() else "")
        summaries.append({
            "case": case, "workload": workload, "requests": len(per_request),
            "memory_gib": config["memory_gib"], "block_size": config["block_size"],
            "policy": config["policy"],
            "num_gpu_blocks": int(blocks[-1]) if blocks else None,
            "evictions": evictions,
            "reuse_gap_samples": len(gaps),
            "mean_request_hit_fraction": mean(row["hit_fraction"] for row in per_request),
            # Fraction of all prompt tokens whose prefill was skipped.
            "token_weighted_hit_rate": (sum(row["cached_tokens"] for row in per_request)
                                        / sum(row["prompt_tokens"] for row in per_request)),
        })
    if not summaries:
        parser.error("No completed experiment cases found")
    write_csv(args.output / "summary.csv", list(summaries[0]), summaries)
    plot(args.output, summaries, baseline)


if __name__ == "__main__":
    main()
