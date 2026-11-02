#!/usr/bin/env python3
"""Plot the Task 3 sweep from <results>/*/summary.json.

    python experiments/plot_sweep.py results/sweep --out figures/task3

Figures:
  fig_cache_size_hit_rate.png    token hit rate vs cache capacity, per policy
  fig_cache_size_ttft.png        p50 / p99 TTFT vs cache capacity (LRU)
  fig_block_size.png             hit rate and never-reused blocks vs block size
  fig_policy_bars.png            policy comparison at each capacity (bars)
  fig_cache_size_evictions.png   evictions and never-reused evicted blocks
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def load(results):
    rows = []
    for p in glob.glob(os.path.join(results, "*", "summary.json")):
        with open(p) as f:
            s = json.load(f)
        s["name"] = os.path.basename(os.path.dirname(p))
        s["kind"] = "single" if s["name"].startswith("single") else "multi"
        rows.append(s)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--out", default="figures/task3")
    ap.add_argument("--block-size-capacity", type=int, default=524288)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.out, exist_ok=True)
    rows = load(args.results)
    if not rows:
        raise SystemExit("no summary.json files found")
    kinds = [k for k in ("single", "multi") if any(r["kind"] == k for r in rows)]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, name), dpi=160)
        plt.close(fig)

    def series(kind, policy, bs=16):
        pts = sorted((r["cache_tokens"], r) for r in rows
                     if r["kind"] == kind and r["policy"] == policy
                     and r["block_size"] == bs and r["cache_tokens"])
        return pts

    # cache size vs hit rate, one panel per workload
    fig, axes = plt.subplots(1, len(kinds), figsize=(5 * len(kinds), 3.7),
                             squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        for pol, mk in zip(("lru", "lfu", "fifo"), "osd"):
            pts = series(kind, pol)
            if pts:
                ax.plot([c for c, _ in pts], [r["token_hit_rate"] for _, r in pts],
                        marker=mk, label=pol.upper())
        ax.set(xscale="log", xlabel="prefix cache capacity (tokens)",
               ylabel="token hit rate", title=f"{kind}-turn", ylim=(0, 1))
        ax.grid(alpha=.3, which="both")
        ax.legend()
    save(fig, "fig_cache_size_hit_rate.png")

    # cache size vs TTFT (LRU)
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    for kind, ls in zip(kinds, ("--", "-")):
        pts = series(kind, "lru")
        if pts:
            xs = [c for c, _ in pts]
            ax.plot(xs, [r["ttft_p50"] for _, r in pts], ls, marker="o",
                    label=f"{kind} p50")
            ax.plot(xs, [r["ttft_p99"] for _, r in pts], ls, marker="^",
                    label=f"{kind} p99")
        base = [r for r in rows if r["kind"] == kind and r["policy"] == "none"]
        if base and base[0]["ttft_p50"] is not None:
            ax.axhline(base[0]["ttft_p50"], color="gray", lw=.8, ls=ls)
    ax.set(xscale="log", yscale="log", xlabel="prefix cache capacity (tokens)",
           ylabel="TTFT (s, simulated)")
    ax.text(.02, .02, "gray lines: no prefix caching (p50)",
            transform=ax.transAxes, fontsize=7)
    ax.grid(alpha=.3, which="both")
    ax.legend(fontsize=7)
    save(fig, "fig_cache_size_ttft.png")

    # block size
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
    for kind in kinds:
        pts = sorted((r["block_size"], r) for r in rows
                     if r["kind"] == kind and r["policy"] == "lru"
                     and r["cache_tokens"] == args.block_size_capacity)
        if pts:
            xs = [b for b, _ in pts]
            axes[0].plot(xs, [r["token_hit_rate"] for _, r in pts],
                         marker="o", label=kind)
            axes[1].plot(xs, [r["frac_blocks_never_hit"] for _, r in pts],
                         marker="o", label=kind)
    axes[0].set(xscale="log", xlabel="block size (tokens)",
                ylabel="token hit rate", ylim=(0, 1))
    axes[1].set(xscale="log", xlabel="block size (tokens)",
                ylabel="fraction of blocks never reused", ylim=(0, 1))
    for ax in axes:
        ax.set_xticks([8, 16, 32, 64, 128])
        ax.set_xticklabels(["8", "16", "32", "64", "128"])
        ax.grid(alpha=.3)
        ax.legend()
    save(fig, "fig_block_size.png")

    # policy bars at every capacity
    caps = sorted({r["cache_tokens"] for r in rows
                   if r["cache_tokens"] and r["block_size"] == 16
                   and r["policy"] in ("lru", "lfu", "fifo")})
    fig, axes = plt.subplots(1, len(kinds), figsize=(5.6 * len(kinds), 3.7),
                             squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        w = 0.8 / 3
        for j, pol in enumerate(("lru", "lfu", "fifo")):
            vals = []
            for c in caps:
                m = [r for r in rows if r["kind"] == kind and r["policy"] == pol
                     and r["block_size"] == 16 and r["cache_tokens"] == c]
                vals.append(m[0]["token_hit_rate"] if m else np.nan)
            ax.bar(np.arange(len(caps)) + j * w, vals, w, label=pol.upper())
        ax.set_xticks(np.arange(len(caps)) + w)
        ax.set_xticklabels([f"{c // 1024}K" for c in caps])
        ax.set(xlabel="cache capacity (tokens)", ylabel="token hit rate",
               title=f"{kind}-turn", ylim=(0, 1))
        ax.legend()
    save(fig, "fig_policy_bars.png")

    # evictions
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    pts = series("multi" if "multi" in kinds else kinds[0], "lru")
    if pts:
        xs = [c for c, _ in pts]
        ax.plot(xs, [r["evictions"] for _, r in pts], marker="o",
                label="evictions")
        ax.plot(xs, [r["evictions"] * (r["frac_evicted_never_hit"] or 0)
                     for _, r in pts], marker="s",
                label="evicted without ever being reused")
    ax.set(xscale="log", xlabel="prefix cache capacity (tokens)",
           ylabel="blocks")
    ax.grid(alpha=.3, which="both")
    ax.legend(fontsize=7)
    save(fig, "fig_cache_size_evictions.png")

    # table
    keys = ["name", "token_hit_rate", "mean_request_hit_fraction",
            "frac_blocks_never_hit", "gap_p50", "ttft_p50", "ttft_p99",
            "evictions"]
    with open(os.path.join(args.out, "table.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in sorted(rows, key=lambda r: r["name"]):
            f.write(",".join("" if r.get(k) is None else
                             (f"{r[k]:.4g}" if isinstance(r[k], float) else str(r[k]))
                             for k in keys) + "\n")
    print(f"wrote figures and table.csv to {args.out}")


if __name__ == "__main__":
    main()
