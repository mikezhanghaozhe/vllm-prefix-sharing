#!/usr/bin/env python3
"""Analyze and plot prefix-sharing statistics (Milestone 2, Task 2).

Inputs (written by run_experiment.py) in a run directory:
    stats.jsonl   server-side events, see vllm/prefix_tracker.py
    client.jsonl  per-request client measurements
    config.json   the experiment's parameters

Metrics (the ones the assignment asks for, plus extras):
  * fraction of each request served from the prefix cache (cached / prompt
    tokens) and the overall token hit rate
  * hits per cache block (per block lifetime, from creation to eviction)
  * time gap between consecutive reuses of a block
  * extras: hit probability by block position, hit fraction by conversation
    turn, share of hits that stay inside one conversation vs cross
    conversations, cache occupancy, TTFT / end-to-end latency, evictions.

Usage:
    python experiments/analyze_run.py compare single=results/single multi=results/multi \
        --out figures/task2
"""
import argparse
import json
import os
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np


# ----------------------------------------------------------------- loading

def _jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # last line may be cut off if the server was killed
    return rows


def load_run(run_dir: str) -> Dict[str, Any]:
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    events: Dict[str, List[Dict[str, Any]]] = {k: [] for k in "rche"}
    meta: Dict[str, Any] = {}
    end: Dict[str, Any] = {}
    for ev in _jsonl(os.path.join(run_dir, "stats.jsonl")):
        k = ev.get("e")
        if k in events:
            events[k].append(ev)
        elif k == "meta":
            meta = ev
        elif k == "end":
            end = ev
    return dict(cfg=cfg, ev=events, meta=meta, end=end,
                client=_jsonl(os.path.join(run_dir, "client.jsonl")))


# ------------------------------------------------------------------ derive

def derive(run: Dict[str, Any]) -> Dict[str, Any]:
    """Arrays used by both the summary and the plots. Times are multiplied by
    the experiment's time-scale so they are in simulated seconds."""
    S = float(run["cfg"].get("time_scale", 1.0))
    ev = run["ev"]
    req = ev["r"]
    plen = np.array([r["plen"] for r in req], dtype=float)
    cached = np.array([r["cached"] for r in req], dtype=float)
    d: Dict[str, Any] = {"S": S}
    d["plen"], d["cached"] = plen, cached
    d["frac"] = cached / np.maximum(plen, 1)
    d["turn"] = np.array([r["turn"] for r in req])
    d["nb"] = np.array([r["nb"] for r in req])
    d["hb"] = np.array([r["hb"] for r in req])
    d["live"] = np.array([r["live"] for r in req])
    d["t_req"] = np.array([r["t"] for r in req])
    # M3: workload of each request, and of the request that created each
    # block (hits are attributed to the block's workload).
    d["wl_req"] = np.array([r.get("w") or "-" for r in req])

    # Hits flagged "p" come from re-prefilling a preempted request over its
    # own blocks; they are not sharing between requests, so leave them out.
    d["n_recompute_hits"] = sum(1 for h in ev["h"] if h.get("p"))
    ev = dict(ev, h=[h for h in ev["h"] if not h.get("p")])
    hits = Counter(h["l"] for h in ev["h"])
    lids = [c["l"] for c in ev["c"]]
    d["hits_per_block"] = np.array([hits.get(l, 0) for l in lids])
    wl_of = {c["l"]: c.get("w") or "-" for c in ev["c"]}
    d["wl_block"] = np.array([wl_of[l] for l in lids])
    d["wl_hit"] = np.array([wl_of.get(h["l"], "-") for h in ev["h"]])
    d["gaps"] = np.array([h["g"] for h in ev["h"]]) * S
    d["same_conv"] = np.array([h["s"] for h in ev["h"]])
    d["n_evictions"] = len(ev["e"])
    # Of the evicted blocks, how many were never reused?
    d["evicted_hits"] = np.array([e["n"] for e in ev["e"]])

    ok = [c for c in run["client"] if c["status"] == 200]
    d["ttft"] = np.array([c["ttft"] for c in ok if c["ttft"] is not None]) * S
    d["wl_ttft"] = np.array([c.get("workload") or "-" for c in ok
                             if c["ttft"] is not None])
    d["e2e"] = np.array([c["e2e"] for c in ok]) * S
    d["n_client"] = len(run["client"])
    d["n_ok"] = len(ok)
    return d


def _q(a: np.ndarray, q: float) -> Optional[float]:
    return float(np.quantile(a, q)) if len(a) else None


def _mean(a: np.ndarray) -> Optional[float]:
    return float(a.mean()) if len(a) else None


def summarize_run(run_dir: str) -> Dict[str, Any]:
    run = load_run(run_dir)
    d = derive(run)
    cfg = run["cfg"]
    bs = int(cfg["block_size"])
    hpb = d["hits_per_block"]
    total_hit_tokens = d["cached"].sum()
    s: Dict[str, Any] = {
        # configuration
        "workload": cfg.get("workload_name"),
        "policy": cfg["eviction_policy"] if cfg.get("prefix_caching", True)
        else "none",
        "prefix_caching": cfg.get("prefix_caching", True),
        "block_size": bs,
        "cache_tokens": cfg.get("cache_tokens"),
        "time_scale": d["S"],
        # requests
        "n_requests": len(d["plen"]),
        "n_client_ok": d["n_ok"],
        "n_client_failed": d["n_client"] - d["n_ok"],
        "token_hit_rate": float(total_hit_tokens / max(d["plen"].sum(), 1)),
        "request_hit_rate": _mean((d["cached"] > 0).astype(float)),
        "mean_request_hit_fraction": _mean(d["frac"]),
        "median_request_hit_fraction": _q(d["frac"], 0.5),
        # blocks
        "blocks_created": int(len(hpb)),
        "frac_blocks_never_hit": _mean((hpb == 0).astype(float)),
        "mean_hits_per_block": _mean(hpb.astype(float)),
        "max_hits_per_block": int(hpb.max()) if len(hpb) else 0,
        "evictions": d["n_evictions"],
        "frac_evicted_never_hit": _mean((d["evicted_hits"] == 0).astype(float)),
        # reuse gaps (simulated seconds)
        "n_hits": int(len(d["gaps"])),
        "n_recompute_hits": d["n_recompute_hits"],
        "gap_p50": _q(d["gaps"], 0.5),
        "gap_p90": _q(d["gaps"], 0.9),
        "gap_p99": _q(d["gaps"], 0.99),
        "frac_hits_same_conversation": _mean(d["same_conv"].astype(float)),
        # occupancy
        "mean_cached_blocks": _mean(d["live"].astype(float)),
        "max_cached_blocks": int(d["live"].max()) if len(d["live"]) else 0,
        # latency (simulated seconds)
        "ttft_mean": _mean(d["ttft"]),
        "ttft_p50": _q(d["ttft"], 0.5),
        "ttft_p99": _q(d["ttft"], 0.99),
        "e2e_mean": _mean(d["e2e"]),
        "e2e_p50": _q(d["e2e"], 0.5),
        "e2e_p99": _q(d["e2e"], 0.99),
        # sanity counters from the tracker (should be 0 when hashes match)
        "tracker_untracked_hits": run["end"].get("untracked_hits"),
        "tracker_evict_unknown": run["end"].get("evict_unknown"),
        "tracker_recomputes": run["end"].get("recomputes"),
    }
    s["by_workload"] = by_workload(d)
    return s


def by_workload(d: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Per-workload metrics (M3). Runs without workload tags get one '-'
    entry equal to the whole run."""
    out: Dict[str, Dict[str, Any]] = {}
    for w in sorted(set(d["wl_req"].tolist())):
        m = d["wl_req"] == w
        mb = d["wl_block"] == w
        mh = d["wl_hit"] == w
        mt = d["wl_ttft"] == w
        hpb = d["hits_per_block"][mb]
        out[w] = {
            "n_requests": int(m.sum()),
            "prompt_tokens": float(d["plen"][m].sum()),
            "token_hit_rate": float(d["cached"][m].sum() /
                                    max(d["plen"][m].sum(), 1)),
            "mean_request_hit_fraction": _mean(d["frac"][m]),
            "blocks_created": int(mb.sum()),
            "frac_blocks_never_hit": _mean((hpb == 0).astype(float)),
            "mean_hits_per_block": _mean(hpb.astype(float)),
            "gap_p50": _q(d["gaps"][mh], 0.5),
            "gap_p90": _q(d["gaps"][mh], 0.9),
            "frac_hits_same_conversation": _mean(
                d["same_conv"][mh].astype(float)),
            "ttft_mean": _mean(d["ttft"][mt]),
            "ttft_p50": _q(d["ttft"][mt], 0.5),
        }
    return out


# ------------------------------------------------------------------- plots

def _cdf(ax, x: np.ndarray, label: str, **kw) -> None:
    if len(x) == 0:
        return
    x = np.sort(x)
    ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=label,
            **kw)


def compare(runs: Dict[str, str], out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    data = {name: derive(load_run(path)) for name, path in runs.items()}
    names = list(data)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, name), dpi=160)
        plt.close(fig)

    # 1. fraction of each request that is served from the prefix cache
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for n in names:
        _cdf(ax, data[n]["frac"], n)
    ax.set(xlabel="fraction of prompt tokens served from prefix cache",
           ylabel="CDF over requests", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    ax.grid(alpha=.3)
    save(fig, "fig1_request_hit_fraction_cdf.png")

    # 2. hits per cache block
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for n in names:
        h = data[n]["hits_per_block"]
        _cdf(ax, np.minimum(h, 50), f"{n} (mean {h.mean():.2f})"
             if len(h) else n)
    ax.set(xlabel="hits per cache block (clipped at 50)",
           ylabel="CDF over blocks", ylim=(0, 1))
    ax.set_xscale("symlog", linthresh=1)
    ax.legend()
    ax.grid(alpha=.3)
    save(fig, "fig2_hits_per_block_cdf.png")

    # 3. time between reuses of a block
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for n in names:
        g = data[n]["gaps"]
        _cdf(ax, np.maximum(g, 1e-3), n)
    ax.set(xlabel="time since the block's previous access (s, simulated)",
           ylabel="CDF over hits", xscale="log", ylim=(0, 1))
    ax.legend()
    ax.grid(alpha=.3, which="both")
    save(fig, "fig3_reuse_gap_cdf.png")

    # 4. which positions of a prompt are hits
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for n in names:
        nb, hb = data[n]["nb"], data[n]["hb"]
        top = int(min(nb.max() if len(nb) else 0, 128))
        pos = np.arange(top)
        elig = np.array([(nb > i).sum() for i in pos])
        hit = np.array([(hb > i).sum() for i in pos])
        ax.plot(pos, hit / np.maximum(elig, 1), label=n)
    ax.set(xlabel="block index within the prompt",
           ylabel="P(block is a prefix cache hit)", ylim=(0, 1))
    ax.legend()
    ax.grid(alpha=.3)
    save(fig, "fig4_hit_prob_by_block_index.png")

    # 5. hit fraction by conversation turn (only for multi-turn runs)
    if any(len(set(data[n]["turn"])) > 1 for n in names):
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for n in names:
            t, f = data[n]["turn"], data[n]["frac"]
            if len(set(t)) == 1:
                # A single-turn run is one point at turn 0, which would sit
                # under the multi-turn run's turn-0 point (same first turns).
                # Draw it as a dashed reference line instead.
                ax.axhline(f.mean() if len(f) else 0, ls="--", lw=1.2,
                           color="gray", label=f"{n} (turn 0 only)")
                continue
            turns = sorted(set(t))
            turns = [x for x in turns if (t == x).sum() >= 5][:15]
            ax.plot(turns, [f[t == x].mean() for x in turns], marker="o",
                    label=n)
        ax.set(xlabel="turn index within the conversation",
               ylabel="mean prefix hit fraction", ylim=(0, 1))
        ax.legend()
        ax.grid(alpha=.3)
        save(fig, "fig5_hit_fraction_by_turn.png")

    # 6. TTFT
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for n in names:
        _cdf(ax, data[n]["ttft"], n)
    ax.set(xlabel="time to first token (s, simulated)", ylabel="CDF",
           xscale="log", ylim=(0, 1))
    ax.legend()
    ax.grid(alpha=.3, which="both")
    save(fig, "fig6_ttft_cdf.png")

    # 7. who benefits from a cached block: same conversation or others?
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    same = [data[n]["same_conv"].mean() if len(data[n]["same_conv"]) else 0
            for n in names]
    x = np.arange(len(names))
    ax.bar(x, same, label="same conversation")
    ax.bar(x, [1 - v for v in same], bottom=same,
           label="other conversation")
    ax.set(xticks=x, xticklabels=names, ylabel="fraction of block hits",
           ylim=(0, 1))
    ax.legend()
    save(fig, "fig7_hit_source.png")

    # 8. cache occupancy over time
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for n in names:
        d = data[n]
        if len(d["t_req"]):
            ax.plot((d["t_req"] - d["t_req"].min()) * d["S"], d["live"],
                    label=n, lw=.8)
    ax.set(xlabel="time (s, simulated)", ylabel="cached blocks (tracked)")
    ax.legend()
    ax.grid(alpha=.3)
    save(fig, "fig8_cache_occupancy.png")

    print(f"figures written to {out_dir}")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary", help="print the summary of one run")
    s.add_argument("run_dir")
    c = sub.add_parser("compare", help="overlay several runs in figures")
    c.add_argument("runs", nargs="+", help="label=run_dir")
    c.add_argument("--out", default="figures")
    args = ap.parse_args(argv)
    if args.cmd == "summary":
        print(json.dumps(summarize_run(args.run_dir), indent=2))
    else:
        runs = dict(r.split("=", 1) for r in args.runs)
        compare(runs, args.out)
        for name, path in runs.items():
            print(f"\n== {name}")
            print(json.dumps(summarize_run(path), indent=2))


if __name__ == "__main__":
    main()
