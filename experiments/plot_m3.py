#!/usr/bin/env python3
"""Figures for Milestone 3 (reads what m3_experiments.py wrote).

    python experiments/plot_m3.py --results results/m3 --out figures/m3

Task 1 (each workload on its own, fixed cache size and block size)
  t1_policy_hit_rate.png   token hit rate per workload and policy (engine),
                           Belady's optimum at the same size (offline)
  t1_capacity_curves.png   hit rate vs cache size per policy (offline)
  t1_reuse_gap_cdf.png     time between reuses of a block (LRU runs)
  t1_reuse_portion.png     how much is reusable: unlimited-cache hit rate and
                           share of blocks never reused
  t1_hit_fraction_cdf.png  fraction of each request served from the cache
Task 2 (the mixed workload)
  t2_mixed_policy.png      hit rate per policy, overall and per workload
  t2_capacity.png          hit rate vs cache size per policy (offline)
  t2_ablation.png          WARD components switched off one at a time
  t2_ttft.png              mean time to first token per policy and workload
  t2_reuse_gap_by_workload.png  reuse gaps of each workload inside the mix
A summary table (markdown) is written next to the figures.
"""
import argparse
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_run  # noqa: E402
from m3_experiments import (TASK1_POLICIES, TASK2_POLICIES,  # noqa: E402
                            WORKLOADS, tag)

# Reference categorical palette (dataviz skill, references/palette.md),
# assigned in fixed order so a policy / workload keeps its color everywhere.
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
         "#6250d6", "#e34948"]
POLICY_ORDER = ["lru", "lfu", "fifo", "ward", "ward:cls=infer",
                "ward:cls=none", "ward:share=0", "ward:ghost=0"]
POLICY_COLOR = {p: SLOTS[i] for i, p in enumerate(POLICY_ORDER)}
POLICY_COLOR["belady"] = "#8a8a85"  # reference, not a policy: neutral gray
POLICY_LABEL = {"lru": "LRU", "lfu": "LFU", "fifo": "FIFO", "ward": "WARD",
                "ward:cls=infer": "WARD (inferred classes)",
                "ward:cls=none": "WARD, one class",
                "ward:share=0": "WARD, no shared split",
                "ward:ghost=0": "WARD, no ghost correction",
                "belady": "Belady (offline optimum)"}
WL_ORDER = list(WORKLOADS)
WL_COLOR = {w: SLOTS[i % len(SLOTS)] for i, w in enumerate(WL_ORDER)}
INK, MUTED = "#2b2b29", "#6f6e69"


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3de",
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
        "lines.linewidth": 2.0, "lines.markersize": 5,
    })
    return plt


def save(plt, fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=170)
    plt.close(fig)
    print("wrote", os.path.join(out, name))


def load_summary(d: str) -> Optional[dict]:
    p = os.path.join(d, "summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


def load_offline(results: str, name: str) -> Optional[dict]:
    p = os.path.join(results, "offline", f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def offline_rate(off: dict, policy: str, cap: int,
                 wl: Optional[str] = None) -> Optional[float]:
    for r in off["results"]:
        if r["policy"] == policy and r["capacity_tokens"] == cap:
            if wl is None:
                return r["token_hit_rate"]
            return r["by_workload"].get(wl, {}).get("token_hit_rate")
    return None


def cdf(ax, x, **kw):
    x = np.sort(np.asarray(x))
    if len(x):
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", **kw)


def grouped_bars(ax, groups: List[str], series: List[str],
                 values: Dict[str, List[Optional[float]]], colors, labels,
                 hatch: Optional[Dict[str, str]] = None):
    n = len(series)
    width = 0.8 / max(n, 1)
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        v = [np.nan if y is None else y for y in values[s]]
        ax.bar(x - 0.4 + width * (i + 0.5), v, width, color=colors[s],
               label=labels.get(s, s), edgecolor="white", linewidth=1.0,
               hatch=(hatch or {}).get(s))
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=20, ha="right")


# ------------------------------------------------------------------ task 1

def task1(results: str, out: str, cap: int, lines: List[str]) -> None:
    plt = setup()
    root = os.path.join(results, "task1")
    wls = [w for w in WL_ORDER
           if load_summary(os.path.join(root, f"{w}_lru"))]
    if not wls:
        print("no Task 1 results yet")
        return
    summ = {(w, p): load_summary(os.path.join(root, f"{w}_{tag(p)}"))
            for w in wls for p in TASK1_POLICIES}
    off = {w: load_offline(results, w) for w in wls}

    # 1. hit rate per workload and policy, plus Belady at the same size
    series = TASK1_POLICIES + ["belady"]
    vals = {p: [summ[(w, p)]["token_hit_rate"] if summ[(w, p)] else None
                for w in wls] for p in TASK1_POLICIES}
    vals["belady"] = [offline_rate(off[w], "belady", cap) if off[w] else None
                      for w in wls]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    grouped_bars(ax, wls, series, vals, POLICY_COLOR, POLICY_LABEL,
                 {"belady": "////"})
    ax.set(ylabel="token hit rate", ylim=(0, 1),
           title=f"Prefix cache hit rate per workload ({cap // 1024}K-token "
           "cache, block 16)")
    ax.legend(ncol=5, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.28))
    save(plt, fig, out, "t1_policy_hit_rate.png")

    lines.append(f"\n### Task 1: token hit rate ({cap // 1024}K-token cache, "
                 "engine; Belady offline)\n")
    lines.append("| workload | " + " | ".join(POLICY_LABEL[p]
                                             for p in series) + " | best |")
    lines.append("|---" * (len(series) + 2) + "|")
    for i, w in enumerate(wls):
        row = [vals[p][i] for p in series]
        engine = {p: vals[p][i] for p in TASK1_POLICIES
                  if vals[p][i] is not None}
        best = POLICY_LABEL[max(engine, key=engine.get)] if engine else "-"
        lines.append(f"| {w} | " + " | ".join(
            "-" if v is None else f"{100 * v:.1f}%" for v in row) +
            f" | {best} |")

    # 2. capacity curves (offline), one panel per workload
    have = [w for w in wls if off[w]]
    if have:
        cols = min(4, len(have))
        rows = (len(have) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols,
                                                      2.6 * rows),
                                 squeeze=False)
        for ax, w in zip(axes.flat, have):
            caps = sorted({r["capacity_tokens"] for r in off[w]["results"]})
            for p in ["lru", "lfu", "fifo", "ward", "belady"]:
                ys = [offline_rate(off[w], p, c) for c in caps]
                if any(y is not None for y in ys):
                    ax.plot([c / 1024 for c in caps], ys, marker="o",
                            color=POLICY_COLOR[p], label=POLICY_LABEL[p],
                            ls="--" if p == "belady" else "-")
            ax.axhline(off[w]["unlimited_hit_rate"], color=MUTED, lw=1,
                       ls=":")
            ax.set(title=w, xscale="log", ylim=(0, 1),
                   xlabel="cache size (K tokens)")
            ax.set_xticks([c / 1024 for c in caps])
            ax.set_xticklabels([f"{c // 1024}" for c in caps], fontsize=7)
        for ax in list(axes.flat)[len(have):]:
            ax.axis("off")
        axes[0][0].set_ylabel("token hit rate")
        h, l = axes[0][0].get_legend_handles_labels()
        fig.legend(h, l, ncol=5, loc="lower center", fontsize=8,
                   bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(os.path.join(out, "t1_capacity_curves.png"), dpi=170)
        plt.close(fig)
        print("wrote", os.path.join(out, "t1_capacity_curves.png"))

    # 3-5 need the LRU runs' event logs
    derived = {w: analyze_run.derive(analyze_run.load_run(
        os.path.join(root, f"{w}_lru"))) for w in wls}

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for w in wls:
        cdf(ax, np.maximum(derived[w]["gaps"], 1e-3), color=WL_COLOR[w],
            label=w, lw=2)
    ax.set(xscale="log", ylim=(0, 1), ylabel="CDF over block reuses",
           xlabel="time since the block's previous access (s)",
           title="How long a block waits to be reused (LRU)")
    ax.legend(fontsize=8)
    save(plt, fig, out, "t1_reuse_gap_cdf.png")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.4))
    unl = [off[w]["unlimited_hit_rate"] if off[w] else np.nan for w in wls]
    never = [summ[(w, "lru")]["frac_blocks_never_hit"] for w in wls]
    x = np.arange(len(wls))
    a1.bar(x, unl, color=[WL_COLOR[w] for w in wls], edgecolor="white")
    a1.set(ylim=(0, 1), ylabel="token hit rate",
           title="Reusable share (unlimited cache)")
    a2.bar(x, never, color=[WL_COLOR[w] for w in wls], edgecolor="white")
    a2.set(ylim=(0, 1), ylabel="fraction of blocks",
           title="Blocks never reused (LRU run)")
    for a in (a1, a2):
        a.set_xticks(x)
        a.set_xticklabels(wls, rotation=25, ha="right")
    save(plt, fig, out, "t1_reuse_portion.png")

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for w in wls:
        cdf(ax, derived[w]["frac"], color=WL_COLOR[w], label=w, lw=2)
    ax.set(xlim=(0, 1), ylim=(0, 1), ylabel="CDF over requests",
           xlabel="fraction of prompt tokens served from the cache",
           title="Per-request prefix sharing (LRU)")
    ax.legend(fontsize=8)
    save(plt, fig, out, "t1_hit_fraction_cdf.png")

    lines.append("\n### Task 1: reuse characteristics (LRU engine run)\n")
    lines.append("| workload | requests | unlimited-cache hit rate | blocks "
                 "never reused | mean hits/block | reuse gap p50 / p90 (s) | "
                 "hits within the session |")
    lines.append("|---|---|---|---|---|---|---|")
    for w, u in zip(wls, unl):
        s = summ[(w, "lru")]
        lines.append(
            f"| {w} | {s['n_requests']} | {100 * u:.1f}% | "
            f"{100 * s['frac_blocks_never_hit']:.1f}% | "
            f"{s['mean_hits_per_block']:.2f} | {s['gap_p50'] or 0:.1f} / "
            f"{s['gap_p90'] or 0:.1f} | "
            f"{100 * (s['frac_hits_same_conversation'] or 0):.1f}% |")


# ------------------------------------------------------------------ task 2

def task2(results: str, out: str, cap: int, lines: List[str]) -> None:
    plt = setup()
    root = os.path.join(results, "task2")
    summ = {p: load_summary(os.path.join(root, f"mixed_{tag(p)}"))
            for p in TASK2_POLICIES}
    pols = [p for p in TASK2_POLICIES if summ[p]]
    off = load_offline(results, "mixed")
    if pols:
        wls = [w for w in summ[pols[0]]["by_workload"] if w != "-"]
        groups = ["overall"] + wls
        vals = {p: [summ[p]["token_hit_rate"]] +
                [summ[p]["by_workload"][w]["token_hit_rate"] for w in wls]
                for p in pols}
        series = list(pols)
        if off:
            vals["belady"] = [offline_rate(off, "belady", cap)] + [
                offline_rate(off, "belady", cap, w) for w in wls]
            series.append("belady")
        fig, ax = plt.subplots(figsize=(8, 3.6))
        grouped_bars(ax, groups, series, vals, POLICY_COLOR, POLICY_LABEL,
                     {"belady": "////"})
        ax.set(ylabel="token hit rate", ylim=(0, 1),
               title=f"Mixed workload ({cap // 1024}K-token cache)")
        ax.legend(ncol=3, fontsize=8, loc="upper center",
                  bbox_to_anchor=(0.5, -0.25))
        save(plt, fig, out, "t2_mixed_policy.png")

        lines.append(f"\n### Task 2: mixed workload ({cap // 1024}K-token "
                     "cache, engine; Belady offline)\n")
        lines.append("| policy | " + " | ".join(groups) +
                     " | mean TTFT (ms) |")
        lines.append("|---" * (len(groups) + 2) + "|")
        for p in series:
            ttft = (f"{1e3 * summ[p]['ttft_mean']:.0f}" if p in summ and
                    summ[p] and summ[p]["ttft_mean"] else "-")
            lines.append(f"| {POLICY_LABEL[p]} | " + " | ".join(
                "-" if v is None else f"{100 * v:.1f}%" for v in vals[p]) +
                f" | {ttft} |")

        fig, ax = plt.subplots(figsize=(7, 3.4))
        tv = {p: [summ[p]["by_workload"][w]["ttft_mean"] * 1e3
                  if summ[p]["by_workload"][w]["ttft_mean"] else None
                  for w in wls] for p in pols}
        grouped_bars(ax, wls, pols, tv, POLICY_COLOR, POLICY_LABEL)
        ax.set(ylabel="mean TTFT (ms, simulated)",
               title="Time to first token in the mix")
        ax.legend(fontsize=8, ncol=3)
        save(plt, fig, out, "t2_ttft.png")

        d = analyze_run.derive(analyze_run.load_run(
            os.path.join(root, "mixed_lru")))
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        for w in wls:
            g = d["gaps"][d["wl_hit"] == w]
            cdf(ax, np.maximum(g, 1e-3), color=WL_COLOR.get(w, INK),
                label=w, lw=2)
        ax.set(xscale="log", ylim=(0, 1), ylabel="CDF over block reuses",
               xlabel="time since the block's previous access (s)",
               title="Reuse gaps inside the mix (LRU)")
        ax.legend(fontsize=8)
        save(plt, fig, out, "t2_reuse_gap_by_workload.png")

    if off:
        caps = sorted({r["capacity_tokens"] for r in off["results"]})
        fig, ax = plt.subplots(figsize=(5.6, 3.8))
        for p in ["lru", "lfu", "fifo", "ward", "ward:cls=infer", "belady"]:
            ys = [offline_rate(off, p, c) for c in caps]
            if any(y is not None for y in ys):
                ax.plot([c / 1024 for c in caps], ys, marker="o",
                        color=POLICY_COLOR[p], label=POLICY_LABEL[p],
                        ls="--" if p == "belady" else "-")
        ax.axhline(off["unlimited_hit_rate"], color=MUTED, lw=1, ls=":",
                   label="unlimited cache")
        ax.set(xscale="log", ylim=(0, 1), ylabel="token hit rate",
               xlabel="cache size (K tokens)",
               title="Mixed workload: hit rate vs cache size (offline)")
        ax.set_xticks([c / 1024 for c in caps])
        ax.set_xticklabels([f"{c // 1024}" for c in caps])
        ax.legend(fontsize=8)
        save(plt, fig, out, "t2_capacity.png")

        abl = ["lru", "ward", "ward:cls=infer", "ward:cls=none",
               "ward:share=0", "ward:ghost=0"]
        abl = [p for p in abl if offline_rate(off, p, caps[0]) is not None]
        vals = {p: [offline_rate(off, p, c) for c in caps] for p in abl}
        fig, ax = plt.subplots(figsize=(8, 3.4))
        grouped_bars(ax, [f"{c // 1024}K" for c in caps], abl, vals,
                     POLICY_COLOR, POLICY_LABEL)
        lo = min(v for vs in vals.values() for v in vs if v is not None)
        ax.set(ylabel="token hit rate", ylim=(max(0, lo - 0.08), 1),
               xlabel="cache size",
               title="WARD ablation on the mixed workload (offline)")
        ax.legend(fontsize=8, ncol=3, loc="upper left")
        save(plt, fig, out, "t2_ablation.png")

        lines.append("\n### Task 2: offline sweep on the mixed workload\n")
        cols = ["lru", "lfu", "fifo", "ward", "ward:cls=infer",
                "ward:cls=none", "ward:share=0", "ward:ghost=0", "belady"]
        cols = [p for p in cols if offline_rate(off, p, caps[0]) is not None]
        lines.append("| cache | " + " | ".join(POLICY_LABEL[p]
                                              for p in cols) + " |")
        lines.append("|---" * (len(cols) + 1) + "|")
        for c in caps:
            lines.append(f"| {c // 1024}K | " + " | ".join(
                f"{100 * offline_rate(off, p, c):.1f}%" for p in cols) + " |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results", default="results/m3")
    ap.add_argument("--out", default="figures/m3")
    ap.add_argument("--cache-tokens", type=int, default=262_144,
                    help="the engine runs' cache size")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lines = ["# Milestone 3 results"]
    task1(args.results, args.out, args.cache_tokens, lines)
    task2(args.results, args.out, args.cache_tokens, lines)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", os.path.join(args.out, "summary.md"))


if __name__ == "__main__":
    main()
