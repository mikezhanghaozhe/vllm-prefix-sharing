"""Measure the Milestone 3 runs and plot them.

    python milestone3/analyze.py m3-results

For every engine case (task1/*, task2/*) it reuses Milestone 2's
measure(): per-request hit fraction, hits per block and reuse gaps, checked
against the cache log. It adds, per workload (from the request ID):
  * token hit rate: prompt tokens served from the cache / all prompt tokens;
  * reuse gap: time between consecutive reuses of a block (Task 2 question 1);
  * hit fraction per request (question 2: how much of a request is reused);
  * hit source: share of hit blocks first computed by another conversation
    (shared prefixes such as system prompts) vs the same one (its history).
Outputs in <results>/: summary.csv, summary.md (the tables) and
  task1_policies.png   token hit rate per workload and policy (Task 1)
  workloads.png        reuse gap, reuse portion and hit source per workload
  task2_mixed.png      the mixed workload: overall and per component (Task 2)
  offline.png          hit rate vs cache size incl. Belady (if offline/ exists)
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from milestone2.analyze import measure  # noqa: E402
from vllm.core.block.common import request_tag  # noqa: E402

# Colors follow the entity, in the reference palette's fixed slot order.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
           "#6a4ce2", "#ec4647"]
POLICY_ORDER = ["LRU", "FIFO", "LFU", "WARD", "WARD:cls=infer"]
# The offline sweep adds WARD with one part switched off (slots 6-8).
OFFLINE_ORDER = POLICY_ORDER + ["WARD:cls=none", "WARD:share=0", "WARD:ghost=0"]
# Two parts of one whole (not entities): neutral, so they can't be mistaken
# for a workload's color in the same figure.
SAME_INK, OTHER_INK = "#4a4a4a", "#b8b8b8"
WORKLOAD_ORDER = ["chat", "agent", "coding", "bailian_chat", "bailian_api",
                  "bailian_think", "bailian_coder"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"


def color(order, name):
    return PALETTE[order.index(name) % len(PALETTE)] if name in order else MUTED


def hit_sources(events):
    """requester workload -> {"same": n, "other": n}: hit blocks first
    computed by the same / another conversation."""
    creator = {}
    out = defaultdict(lambda: {"same": 0, "other": 0})
    for event in events:
        if event["event"] == "admit":
            creator[event["block_hash"]] = request_tag(event.get("owner"))[1]
        elif event["event"] == "prefill":
            workload, conversation = request_tag(event["request_id"])
            for _, block_hash in event["hits"]:
                made_by = creator.get(block_hash)
                key = "same" if made_by == conversation else "other"
                out[workload or "-"][key] += 1
    return out


def summarize(rows, gaps, sources, scope):
    prompt = sum(row["prompt_tokens"] for row in rows)
    cached = sum(row["cached_tokens"] for row in rows)
    gap_values = [gap["gap_s"] for gap in gaps]
    hits = sources["same"] + sources["other"]
    return {"scope": scope, "requests": len(rows), "prompt_tokens": prompt,
            "token_hit_rate": cached / prompt if prompt else 0.0,
            "mean_hit_fraction": mean(row["hit_fraction"] for row in rows),
            "reuse_gap_median_s": median(gap_values) if gap_values else None,
            "other_conversation_hit_share": sources["other"] / hits if hits else None}


def analyze_case(path):
    config = json.loads((path / "config.json").read_text())
    requests = json.loads((path / "requests.json").read_text())
    events = [json.loads(line) for line in (path / "cache.jsonl").open()]
    per_request, _, gaps, evictions = measure(requests, iter(events))
    sources = hit_sources(events)
    for row in per_request:
        row["app"] = request_tag(row["request_id"])[0] or config["app"]
    for gap in gaps:
        gap["app"] = request_tag(gap["request_id"])[0] or config["app"]
    task = path.parent.name
    base = {"task": task, "case": path.name, "app": config["app"],
            "policy": config["policy"], "cache_blocks": config.get("num_gpu_blocks"),
            "evictions": evictions}
    total = {"same": sum(s["same"] for s in sources.values()),
             "other": sum(s["other"] for s in sources.values())}
    summaries = [dict(base, **summarize(per_request, gaps, total, "all"))]
    apps = sorted({row["app"] for row in per_request})
    if len(apps) > 1:  # the mix: one row per component
        for app in apps:
            summaries.append(dict(base, **summarize(
                [r for r in per_request if r["app"] == app],
                [g for g in gaps if g["app"] == app],
                sources.get(app, {"same": 0, "other": 0}), app)))
    return summaries, per_request, gaps, sources


# ------------------------------------------------------------------ plots


def setup_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "font.size": 9})
    return plt


def grouped_bars(ax, groups, series, value, series_order):
    """One cluster per group, one bar per series (2px gaps between bars)."""
    width = 0.8 / max(len(series), 1)
    for i, name in enumerate(series):
        xs = [g + (i - (len(series) - 1) / 2) * width for g in range(len(groups))]
        ys = [value(group, name) for group in groups]
        ax.bar(xs, [y if y is not None else 0 for y in ys], width,
               color=color(series_order, name), edgecolor="white",
               linewidth=1.5, label=name)
    ax.set_xticks(range(len(groups)), groups, rotation=20, ha="right")


def plot_task1(plt, rows, out):
    task1 = [r for r in rows if r["task"] == "task1" and r["scope"] == "all"]
    if not task1:
        return
    apps = [a for a in WORKLOAD_ORDER if any(r["app"] == a for r in task1)]
    policies = [p for p in POLICY_ORDER if any(r["policy"] == p for r in task1)]
    table = {(r["app"], r["policy"]): r["token_hit_rate"] for r in task1}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    grouped_bars(axes[0], apps, policies, lambda a, p: table.get((a, p)), POLICY_ORDER)
    axes[0].set(ylabel="Token hit rate", ylim=(0, 1),
                title="Prompt tokens served from the cache")
    others = [p for p in policies if p != "LRU"]
    grouped_bars(axes[1], apps, others,
                 lambda a, p: (None if (a, p) not in table or (a, "LRU") not in table
                               else 100 * (table[(a, p)] - table[(a, "LRU")])),
                 POLICY_ORDER)
    axes[1].axhline(0, color=MUTED, linewidth=1)
    axes[1].set(ylabel="Difference from LRU (percentage points)",
                title="Each policy relative to LRU")
    axes[0].legend(ncols=len(policies), loc="upper left")
    fig.savefig(out / "task1_policies.png", dpi=180)
    plt.close(fig)


def cdf(ax, values, **style):
    values = sorted(values)
    if values:
        ax.step(values, [(i + 1) / len(values) for i in range(len(values))],
                where="post", linewidth=2, **style)


def plot_workloads(plt, details, out):
    """Reuse characteristics from each workload's LRU run (Task 2's
    questions: how soon, how much and from whom blocks are reused)."""
    lru = {app: d for (app, policy), d in details.items() if policy == "LRU"
           and app in WORKLOAD_ORDER}
    if not lru:
        return
    apps = [a for a in WORKLOAD_ORDER if a in lru]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
    for i, app in enumerate(apps):
        per_request, gaps, _ = lru[app]
        style = dict(color=color(WORKLOAD_ORDER, app), label=app,
                     linestyle=["-", "--", ":"][i % 3])
        cdf(axes[0], [max(g["gap_s"], 1e-3) for g in gaps], **style)
        cdf(axes[1], [r["hit_fraction"] for r in per_request], **style)
    axes[0].set(xscale="log",
                xlabel="Time between reuses of a block (s, log; 0 shown at 1 ms)",
                ylabel="CDF", ylim=(0, 1.02), title="How soon blocks are reused")
    axes[1].set(xlabel="Fraction of the prompt served from the cache",
                ylabel="CDF", ylim=(0, 1.02), title="How much of a request is reused")
    axes[0].legend(loc="lower right")
    same, other = [], []
    for app in apps:
        sources = lru[app][2]
        total = {"same": sum(s["same"] for s in sources.values()),
                 "other": sum(s["other"] for s in sources.values())}
        hits = total["same"] + total["other"]
        same.append(total["same"] / hits if hits else 0)
        other.append(total["other"] / hits if hits else 0)
    axes[2].bar(apps, same, color=SAME_INK, edgecolor="white", linewidth=1.5,
                label="same conversation (its history)")
    axes[2].bar(apps, other, bottom=same, color=OTHER_INK, edgecolor="white",
                linewidth=1.5, label="another conversation (shared prefix)")
    axes[2].set(ylabel="Share of hit blocks", ylim=(0, 1.22),
                title="Who computed the reused blocks")
    axes[2].tick_params(axis="x", rotation=20)
    axes[2].legend(loc="upper left", ncols=1)
    fig.savefig(out / "workloads.png", dpi=180)
    plt.close(fig)


def plot_task2(plt, rows, out):
    task2 = [r for r in rows if r["task"] == "task2"]
    if not task2:
        return
    policies = [p for p in POLICY_ORDER if any(r["policy"] == p for r in task2)]
    overall = {r["policy"]: r["token_hit_rate"] for r in task2 if r["scope"] == "all"}
    parts = [a for a in WORKLOAD_ORDER if any(r["scope"] == a for r in task2)]
    table = {(r["scope"], r["policy"]): r["token_hit_rate"] for r in task2}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 2.2]})
    axes[0].bar(policies, [overall.get(p, 0) for p in policies],
                color=[color(POLICY_ORDER, p) for p in policies],
                edgecolor="white", linewidth=1.5)
    values = [overall[p] for p in policies if p in overall]
    if values:
        axes[0].set_ylim(max(0, min(values) - 0.1), min(1, max(values) + 0.05))
    axes[0].set(ylabel="Token hit rate", title="Mixed workload, all requests")
    axes[0].tick_params(axis="x", rotation=20)
    if parts:
        grouped_bars(axes[1], parts, policies, lambda a, p: table.get((a, p)),
                     POLICY_ORDER)
        axes[1].set(ylabel="Token hit rate", ylim=(0, 1),
                    title="Per component of the mix")
        axes[1].legend(ncols=len(policies), loc="upper left")
    fig.savefig(out / "task2_mixed.png", dpi=180)
    plt.close(fig)


def plot_offline(plt, results, out):
    files = sorted((results / "offline").glob("*.json"))
    if not files:
        return
    cols = (len(files) + 1) // 2 if len(files) > 1 else 1
    fig, axes = plt.subplots(2 if len(files) > 1 else 1, cols,
                             figsize=(4.2 * cols, 7 if len(files) > 1 else 3.8),
                             layout="constrained", squeeze=False)
    handles = {}
    for ax, file in zip(axes.flat, files):
        data = json.loads(file.read_text())
        curves = defaultdict(list)
        for res in data["results"]:
            curves[res["policy"]].append((res["capacity_tokens"], res["token_hit_rate"]))
        sizes = sorted({x for points in curves.values() for x, _ in points})
        for policy, points in curves.items():
            points.sort()
            xs, ys = zip(*points)
            if policy.upper() == "BELADY":
                (line,) = ax.plot(xs, ys, color=INK, linestyle="--", linewidth=1.5)
                handles.setdefault("Belady (optimal)", line)
            elif policy in OFFLINE_ORDER:
                i = OFFLINE_ORDER.index(policy)
                (line,) = ax.plot(xs, ys, color=PALETTE[i], marker=MARKERS[i],
                                  markersize=5, linewidth=2,
                                  linestyle="-" if policy in POLICY_ORDER else ":")
                handles.setdefault(policy, line)
        ax.set(xscale="log", title=data["app"], ylim=(0, 1),
               xlabel="Cache size (tokens, log)", ylabel="Token hit rate")
        ax.set_xticks(sizes, [f"{s // 1024}K" if s < 1 << 20 else f"{s / (1 << 20):g}M"
                              for s in sizes])
        ax.minorticks_off()
    for ax in list(axes.flat)[len(files):]:
        ax.set_visible(False)
    order = [p for p in OFFLINE_ORDER if p in handles] + (
        ["Belady (optimal)"] if "Belady (optimal)" in handles else [])
    fig.legend([handles[p] for p in order], order, loc="outside lower center",
               ncols=min(len(order), 5), frameon=False)
    fig.savefig(out / "offline.png", dpi=180)
    plt.close(fig)


def write_markdown(rows, results):
    lines = ["# Milestone 3 results", ""]
    task1 = [r for r in rows if r["task"] == "task1" and r["scope"] == "all"]
    if task1:
        policies = [p for p in POLICY_ORDER if any(r["policy"] == p for r in task1)]
        table = {(r["app"], r["policy"]): r for r in task1}
        lines += ["## Task 1: token hit rate per workload", "",
                  "| workload | " + " | ".join(policies) + " | best |",
                  "|---" * (len(policies) + 2) + "|"]
        for app in [a for a in WORKLOAD_ORDER if any(r["app"] == a for r in task1)]:
            vals = {p: table[(app, p)]["token_hit_rate"] for p in policies
                    if (app, p) in table}
            # Policies within 0.001 of the top share it; all of them = tie.
            top = max(vals.values()) if vals else None
            leaders = [p for p in policies if p in vals and vals[p] >= top - 5e-4]
            best = ("-" if not vals else "tie" if len(leaders) == len(vals)
                    else " / ".join(leaders))
            lines.append(f"| {app} | " + " | ".join(
                f"{vals[p]:.3f}" if p in vals else "-" for p in policies) + f" | {best} |")
        lines += ["", "Evictions per run:", "",
                  "| workload | " + " | ".join(policies) + " |",
                  "|---" * (len(policies) + 1) + "|"]
        for app in [a for a in WORKLOAD_ORDER if any(r["app"] == a for r in task1)]:
            lines.append(f"| {app} | " + " | ".join(
                str(table[(app, p)]["evictions"]) if (app, p) in table else "-"
                for p in policies) + " |")
        lines.append("")
    task2 = [r for r in rows if r["task"] == "task2"]
    if task2:
        scopes = ["all"] + [a for a in WORKLOAD_ORDER if any(r["scope"] == a for r in task2)]
        policies = [p for p in POLICY_ORDER if any(r["policy"] == p for r in task2)]
        table = {(r["scope"], r["policy"]): r["token_hit_rate"] for r in task2}
        lines += ["## Task 2: mixed workload, token hit rate", "",
                  "| policy | " + " | ".join(scopes) + " |",
                  "|---" * (len(scopes) + 1) + "|"]
        for p in policies:
            lines.append(f"| {p} | " + " | ".join(
                f"{table[(s, p)]:.3f}" if (s, p) in table else "-" for s in scopes) + " |")
        lines.append("")
    (results / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    rows, details = [], {}
    for path in sorted(args.results.glob("task*/*/requests.json")):
        case = path.parent
        summaries, per_request, gaps, sources = analyze_case(case)
        rows += summaries
        details[(summaries[0]["app"], summaries[0]["policy"])] = (per_request, gaps, sources)
        print(f"{case.parent.name}/{case.name}: token hit rate "
              f"{summaries[0]['token_hit_rate']:.4f}, "
              f"{summaries[0]['evictions']} evictions", flush=True)
    if not rows:
        parser.error(f"No finished case under {args.results}")
    with (args.results / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_markdown(rows, args.results)
    plt = setup_plt()
    plot_task1(plt, rows, args.results)
    plot_workloads(plt, details, args.results)
    plot_task2(plt, rows, args.results)
    plot_offline(plt, args.results, args.results)


if __name__ == "__main__":
    main()
