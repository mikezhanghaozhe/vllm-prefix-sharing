"""Analyze block hit counts and observed gaps between repeated cache hits.

Inputs, written by SimulatorExecutor with VLLM_M2_BLOCK_METRICS_PATH:

    milestone2/results/single_blocks.jsonl
    milestone2/results/multi_blocks.jsonl

Run: python milestone2/analyze_blocks.py

One hit is one request reusing one full logical prefix block. A logical block
is identified by its token prefix, not a GPU slot that might be recycled.
The time-gap statistic covers *successive observed cache hits*, not the time
from initial block creation to its first reuse. No eviction duration is inferred.
"""

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


RESULTS = Path(__file__).resolve().parent / "results"
OUTPUT = RESULTS / "analysis"


def load_events(mode: str) -> list[dict]:
    path = RESULTS / f"{mode}_blocks.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Restart the simulator with "
            f"VLLM_M2_BLOCK_METRICS_PATH set to this file, then replay {mode}."
        )

    events = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
                events.append(event)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
    if not events:
        raise ValueError(f"No reused cache blocks recorded in {path}")
    return events


def percentile(values: list[float], fraction: float) -> float:
    values = sorted(values)
    if not values:
        return float("nan")
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * fraction
    lower = int(position)
    weight = position - lower
    return values[lower] * (1 - weight) + values[min(lower + 1, len(values) - 1)] * weight


def analyze_mode(mode: str, events: list[dict]) -> tuple[dict, list[dict], list[float]]:
    by_key = defaultdict(list)
    for event in events:
        by_key[event["block_key"]].append(event)

    block_rows = []
    gaps = []
    for key, block_events in by_key.items():
        block_events.sort(key=lambda event: event["timestamp_s"])
        # The executor keeps a cumulative count for each logical prefix block.
        # Validate this to catch accidental log concatenation or server restarts.
        expected_counts = list(range(1, len(block_events) + 1))
        actual_counts = sorted(int(event["hit_count"]) for event in block_events)
        if actual_counts != expected_counts:
            raise ValueError(
                f"Invalid hit counts for {mode} block {key}: {actual_counts}. "
                "Use a fresh block log for each server run."
            )

        observed_gaps = [float(event["reuse_gap_s"])
                         for event in block_events
                         if event.get("reuse_gap_s") is not None]
        if len(observed_gaps) != len(block_events) - 1:
            raise ValueError(f"Incorrect gap count for {mode} block {key}")
        gaps.extend(observed_gaps)

        block_rows.append({
            "mode": mode,
            "block_key": key,
            "hit_count": len(block_events),
            "first_reuse_timestamp_s": min(e["timestamp_s"] for e in block_events),
            "last_reuse_timestamp_s": max(e["timestamp_s"] for e in block_events),
            "physical_block_ids_observed": "|".join(
                str(i) for i in sorted({int(e["physical_block_id"]) for e in block_events})
            ),
        })

    hits_per_block = [len(events_for_key) for events_for_key in by_key.values()]
    summary = {
        "mode": mode,
        "block_reuse_hits": len(events),
        "unique_reused_prefix_blocks": len(by_key),
        "blocks_reused_at_least_twice": sum(hits >= 2 for hits in hits_per_block),
        "mean_hits_per_reused_block": statistics.mean(hits_per_block),
        "median_hits_per_reused_block": statistics.median(hits_per_block),
        "p95_hits_per_reused_block": percentile(hits_per_block, 0.95),
        "max_hits_for_one_block": max(hits_per_block),
        "observed_inter_reuse_gaps": len(gaps),
        "median_inter_reuse_gap_s": statistics.median(gaps) if gaps else "",
        "p95_inter_reuse_gap_s": percentile(gaps, 0.95) if gaps else "",
    }
    return summary, block_rows, gaps


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_cdf(ax, values: list[float], label: str) -> None:
    if not values:
        return
    values = sorted(values)
    x = [values[0]] + values
    y = [0.0] + [i / len(values) for i in range(1, len(values) + 1)]
    ax.step(x, y, where="post", linewidth=2, label=label)


def make_plots(results: dict[str, tuple[dict, list[dict], list[float]]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("Install matplotlib for PNG plots: uv pip install matplotlib")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    for mode, (_, blocks, _) in results.items():
        plot_cdf(ax, [block["hit_count"] for block in blocks], mode.title())
    ax.set(xlabel="Observed cache hits per reused logical block",
           ylabel="Fraction of reused blocks (CDF)",
           title="Block reuse frequency", ylim=(0, 1))
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT / "block_hit_count_cdf.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for mode, (_, _, gaps) in results.items():
        plot_cdf(ax, gaps, f"{mode.title()} (n={len(gaps)})")
    ax.set(xlabel="Time between successive observed hits (seconds)",
           ylabel="Fraction of reuse gaps (CDF)",
           title="Block inter-reuse time", ylim=(0, 1))
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT / "block_reuse_gap_cdf.png", dpi=180)
    plt.close(fig)


def main() -> None:
    results = {}
    for mode in ("single", "multi"):
        events = load_events(mode)
        results[mode] = analyze_mode(mode, events)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_csv(OUTPUT / "block_summary.csv",
             [result[0] for result in results.values()])
    save_csv(OUTPUT / "block_details.csv",
             [row for _, rows, _ in results.values() for row in rows])

    for mode, (summary, _, _) in results.items():
        print(f"\n{mode.title()}-turn block reuse" if mode == "single" else
              "\nMulti-turn block reuse")
        print(f"  Cache block hits: {summary['block_reuse_hits']}")
        print(f"  Distinct reused prefix blocks: {summary['unique_reused_prefix_blocks']}")
        print(f"  Blocks hit at least twice: {summary['blocks_reused_at_least_twice']}")
        print(f"  Mean hits per block: {summary['mean_hits_per_reused_block']:.2f}")
        print(f"  Median hits per block: {summary['median_hits_per_reused_block']:.2f}")
        print(f"  Maximum hits for one block: {summary['max_hits_for_one_block']}")
        print(f"  Measured gaps between hits: {summary['observed_inter_reuse_gaps']}")
        if summary["observed_inter_reuse_gaps"]:
            print(f"  Median gap: {summary['median_inter_reuse_gap_s']:.3f}s")
            print(f"  P95 gap: {summary['p95_inter_reuse_gap_s']:.3f}s")

    make_plots(results)
    print(f"\nResults saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
