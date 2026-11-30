"""Print M3 gains in absolute percentage points, computed from the committed CSVs.

Points = 100 × (hit fraction of one policy − hit fraction of the other), from
the 4-decimal values in the CSVs, rounded to 1 decimal only at the end.

    python milestone3/points.py
"""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parent.parent / "m3-results"


def read(path):
    with (RESULTS / path).open() as f:
        return list(csv.DictReader(f))


def pts(a, b):
    return f"{100 * (a - b):+.1f}"


def task2(path, hit, lecar3, lecar, baselines):
    table = defaultdict(dict)  # (trace, blocks, scope) -> policy -> hit
    for r in read(path):
        table[(r["trace"], r["blocks"], r["scope"])][r["policy"]] = float(r[hit])
    print(f"\n== {path} ==")
    print("trace         blocks  LeCaR3-LRU  LeCaR3-best  LeCaR3-LeCaR  "
          "per workload LRU -> LeCaR3")
    for (trace, blocks, scope), p in sorted(table.items()):
        if scope != "all" or lecar3 not in p:
            continue
        best = max(p[b] for b in baselines)
        workloads = "  ".join(
            f"{w} {100 * table[(trace, blocks, w)]['LRU']:.1f}->"
            f"{100 * table[(trace, blocks, w)][lecar3]:.1f} "
            f"({pts(table[(trace, blocks, w)][lecar3], table[(trace, blocks, w)]['LRU'])})"
            for w in ("chat", "agent", "api") if (trace, blocks, w) in table)
        print(f"{trace:13} {blocks:>6}  {pts(p[lecar3], p['LRU']):>10}  "
              f"{pts(p[lecar3], best):>11}  {pts(p[lecar3], p[lecar]):>12}  {workloads}")


def stress_offline():
    rows = read("adaptivity/summary.csv")
    for r in rows:
        h = {k[:-4]: float(v) for k, v in r.items() if k.endswith("_hit")}
        r["vs_lru"] = 100 * (h["LeCaR3"] - h["LRU"])
        r["vs_best"] = 100 * (h["LeCaR3"] - max(h["LRU"], h["FIFO"], h["LFU"]))
        r["vs_lecar"] = 100 * (h["LeCaR3"] - h["LeCaR"])
    print(f"\n== adaptivity/summary.csv ({len(rows)} environments, mean of 5 seeds) ==")
    groups = [("blocks", lambda r: r["blocks"]), ("API share", lambda r: r["api_share"]),
              ("think chat/agent", lambda r: f"{r['chat_think_s']}/{r['agent_think_s']}"),
              ("start rate", lambda r: r["start_rate"])]
    for label, key in groups:
        print(f"{label}:")
        for value in sorted({key(r) for r in rows}, key=lambda v: float(v.split('/')[0])):
            part = [r for r in rows if key(r) == value]
            print(f"  {value:>10}  vs LRU {mean(r['vs_lru'] for r in part):+.1f}  "
                  f"vs best baseline {mean(r['vs_best'] for r in part):+.1f} "
                  f"(worst {min(r['vs_best'] for r in part):+.1f})")
    print(f"all: vs LRU {mean(r['vs_lru'] for r in rows):+.1f} "
          f"(worst {min(r['vs_lru'] for r in rows):+.1f}); "
          f"vs best baseline {mean(r['vs_best'] for r in rows):+.1f} "
          f"(worst {min(r['vs_best'] for r in rows):+.1f}); "
          f"vs LeCaR {mean(r['vs_lecar'] for r in rows):+.1f}")
    print(f"  at least as good as LRU: {sum(r['vs_lru'] >= 0 for r in rows)}; "
          f"at least as good as best baseline: {sum(r['vs_best'] >= 0 for r in rows)}; "
          f"within 1 point of best baseline: {sum(r['vs_best'] >= -1 for r in rows)}")


def stress_engine():
    envs = defaultdict(dict)
    for r in read("adaptivity_engine/results.csv"):
        key = (r["api_share"], r["start_rate"], r["chat_think_s"], r["agent_think_s"],
               r["blocks"])
        envs[key][r["policy"]] = (float(r["engine_hit"]), float(r["offline_hit"]))
    print("\n== adaptivity_engine/results.csv (seed 1) ==")
    print("api start think  blocks  | engine: vs LRU  vs best  vs LeCaR | offline: vs best")
    for key, p in envs.items():
        e = {k: v[0] for k, v in p.items()}
        o = {k: v[1] for k, v in p.items()}
        best_e = max(e[b] for b in ("LRU", "FIFO", "LFU"))
        best_o = max(o[b] for b in ("LRU", "FIFO", "LFU"))
        print(f"{key[0]:>4} {key[1]:>4} {key[2]}/{key[3]:<4} {key[4]:>6}  | "
              f"{pts(e['LECAR3'], e['LRU']):>6}  {pts(e['LECAR3'], best_e):>6}  "
              f"{pts(e['LECAR3'], e['LECAR']):>6} | {pts(o['LECAR3'], best_o):>6}")


if __name__ == "__main__":
    task2("task2_engine/results.csv", "engine_hit", "LECAR3", "LECAR", ("LRU", "LFU"))
    task2("task2/results.csv", "mean_hit_fraction", "LeCaR3", "LeCaR", ("LRU", "FIFO", "LFU"))
    stress_offline()
    stress_engine()
