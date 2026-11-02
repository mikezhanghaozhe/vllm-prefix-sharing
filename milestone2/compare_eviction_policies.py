"""Compare LRU, FIFO and LFU from one or more completed sweep summaries.

Run from the repository root, after the experiments have finished:

    python milestone2/compare_eviction_policies.py --summaries \
      milestone2/results/sweeps/<lru-run>/summary.csv \
      milestone2/results/sweeps/<fifo-lfu-run>/summary.csv

Prints the 0.1 GiB, 16-token baseline, writes merged CSV data, and generates
cache-reuse and latency plots comparing policies for each block size.
"""

import argparse
import csv
from pathlib import Path


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "analysis" / "eviction_policies"


def read_summaries(paths: list[Path]) -> list[dict]:
    rows = []
    seen = set()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing sweep summary: {path}")
        with path.open(newline="", encoding="utf-8") as file:
            for item in csv.DictReader(file):
                policy = item["eviction_policy"].lower()
                memory = float(item["kv_cache_gb"])
                block_size = int(item["block_size"])
                key = (item["mode"], policy, memory, block_size)
                if key in seen:
                    raise ValueError(f"Duplicate configuration {key}. Select each run once.")
                seen.add(key)
                rows.append({
                    "mode": item["mode"],
                    "policy": policy,
                    "cache_gb": memory,
                    "block_size": block_size,
                    "requests": int(item["requests"]),
                    "matching_responses": int(item["matching_responses"]),
                    "prompt_tokens": int(item["prompt_tokens"]),
                    "cached_tokens": int(item["cached_tokens"]),
                    "reuse_pct": float(item["token_weighted_cached_pct"]),
                    "mean_latency_s": float(item["mean_latency_s"]),
                    "p95_latency_s": float(item["p95_latency_s"]),
                    "cache_block_hits": int(item["cache_block_hits"]),
                    "run_directory": item["run_directory"],
                })
    if not rows:
        raise ValueError("No completed configurations were found")

    modes = {r["mode"] for r in rows}
    request_counts = {r["requests"] for r in rows}
    prompt_lengths = {r["prompt_tokens"] for r in rows}
    if len(modes) != 1 or len(request_counts) != 1 or len(prompt_lengths) != 1:
        raise ValueError(
            "Summaries do not use the same workload. Compare only matching "
            "trace selections and client request counts."
        )
    if any(r["matching_responses"] != r["requests"] for r in rows):
        raise ValueError("A sweep contained responses that did not match the trace")
    return sorted(rows, key=lambda r: (r["cache_gb"], r["block_size"], r["policy"]))


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_plots(rows: list[dict], output: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("Install matplotlib to generate comparison figures: uv pip install matplotlib")
        return

    sizes = sorted({r["block_size"] for r in rows})
    policies = sorted({r["policy"] for r in rows})
    labels = {"lru": "LRU", "fifo": "FIFO", "lfu": "LFU"}
    colors = {"lru": "#4472c4", "fifo": "#ed7d31", "lfu": "#70ad47"}

    for key, ylabel, title, name in (
        ("reuse_pct", "Cached prompt tokens (%)",
         "Prefix reuse by eviction policy", "eviction_reuse.png"),
        ("mean_latency_s", "Mean client request latency (s)",
         "Simulated latency by eviction policy", "eviction_latency.png"),
    ):
        fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 4.5),
                                 sharey=True, squeeze=False)
        for index, size in enumerate(sizes):
            ax = axes[0][index]
            for policy in policies:
                selected = sorted(
                    (r for r in rows
                     if r["policy"] == policy and r["block_size"] == size),
                    key=lambda r: r["cache_gb"],
                )
                if not selected:
                    continue
                ax.plot(
                    [r["cache_gb"] for r in selected],
                    [r[key] for r in selected],
                    marker="o", linewidth=2,
                    color=colors.get(policy),
                    label=labels.get(policy, policy),
                )
            ax.set(xlabel="KV-cache capacity (GiB)",
                   title=f"{size}-token blocks")
            ax.grid(alpha=0.25)
            if index == 0:
                ax.set_ylabel(ylabel)
            if key == "reuse_pct":
                ax.set_ylim(0, 100)
        axes[0][0].legend()
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(output / name, dpi=180)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", required=True, nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--baseline-cache-gb", type=float, default=0.1)
    parser.add_argument("--baseline-block-size", type=int, default=16)
    args = parser.parse_args()

    rows = read_summaries(args.summaries)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "combined.csv", rows)
    make_plots(rows, output)

    baseline = [
        r for r in rows if r["cache_gb"] == args.baseline_cache_gb
        and r["block_size"] == args.baseline_block_size
    ]
    print(f"\nBaseline comparison: {args.baseline_cache_gb:g} GiB, "
          f"{args.baseline_block_size}-token blocks")
    for r in baseline:
        print(f"  {r['policy'].upper():4s}: reuse={r['reuse_pct']:.2f}%, "
              f"mean latency={r['mean_latency_s']:.3f}s")
    if len({r["policy"] for r in rows}) < 3:
        print("Only the provided policies are shown; all three are needed "
              "for the complete comparison.")
    print(f"\nCombined results saved to: {output}")


if __name__ == "__main__":
    main()
