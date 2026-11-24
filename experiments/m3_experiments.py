#!/usr/bin/env python3
"""Milestone 3 experiment driver: Task 1 (best policy per workload) and
Task 2 (best policy for a mixed workload).

    python experiments/m3_experiments.py task1 [--workloads chat agent ...]
    python experiments/m3_experiments.py task2
    python experiments/plot_m3.py --results results/m3 --out figures/m3

Each run is skipped when its result already exists, so the driver can be
stopped and resumed. Results:
    results/m3/task1/<workload>_<policy>/    engine runs (run_experiment.py)
    results/m3/task2/mixed_<policy>/
    results/m3/offline/<workload>.json       offline capacity sweeps incl.
                                             Belady (offline_cache_sim.py),
                                             timed by the workload's LRU run

Engine runs: block size 16 and one cache size (--cache-tokens, default 256K
tokens) for every workload, varying only the policy, as the handout asks.
The offline sweep adds the other capacities and Belady's optimum.
Workloads with timestamps (Bailian) or real tool delays (CC-Bench) need
--time-scale 1 to keep their timing; the default is 1 for every run.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))

# name -> (workload file, extra run_experiment.py arguments)
WORKLOADS: Dict[str, tuple] = {
    "chat": ("sharegpt_multi.jsonl", ["--rate", "2", "--think-mean", "10"]),
    "agent": ("agentbank.jsonl", ["--rate", "1"]),
    "coding": ("ccbench.jsonl", ["--rate", "0.1", "--max-model-len",
                                 "32768"]),
    "bailian_chat": ("bailian_chat.jsonl", ["--max-model-len", "32768"]),
    "bailian_api": ("bailian_api.jsonl", ["--max-model-len", "32768"]),
    "bailian_think": ("bailian_think.jsonl", ["--max-model-len", "32768"]),
    "bailian_coder": ("bailian_coder.jsonl", ["--max-model-len", "32768"]),
}
TASK1_POLICIES = ["lru", "lfu", "fifo", "ward"]
TASK2_POLICIES = ["lru", "lfu", "fifo", "ward", "ward:cls=infer"]
OFFLINE_POLICIES = ["lru", "lfu", "fifo", "belady", "ward"]
ABLATIONS = ["ward:cls=infer", "ward:cls=none", "ward:share=0",
             "ward:ghost=0"]
CAPACITIES = [65_536, 131_072, 262_144, 524_288, 1_048_576]


def tag(policy: str) -> str:
    return policy.replace(":", "_").replace(",", "_").replace("=", "-")


def run(cmd: List[str], done_file: str, log: str) -> None:
    if os.path.exists(done_file):
        print(f"[skip] {done_file}", flush=True)
        return
    print("[run ]", " ".join(cmd[1:4]), "...", flush=True)
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"[{'done' if rc == 0 else 'FAIL'}] {done_file} (log: {log})",
          flush=True)


def engine_run(name: str, workload: str, extra: List[str], policy: str,
               out: str, args) -> None:
    cmd = [sys.executable, os.path.join(HERE, "run_experiment.py"),
           "--workload", workload, "--out", out, "--eviction-policy", policy,
           "--cache-tokens", str(args.cache_tokens), "--block-size", "16",
           "--time-scale", str(args.time_scale)] + extra
    run(cmd, os.path.join(out, "summary.json"), out + ".log")


def offline_run(workload: str, timing: str, policies: List[str],
                out: str) -> None:
    cmd = [sys.executable, os.path.join(HERE, "offline_cache_sim.py"),
           "--workload", workload, "--timing", timing, "--capacities",
           *map(str, CAPACITIES), "--policies", *policies, "--out", out]
    if not os.path.exists(os.path.join(timing, "client.jsonl")):
        print(f"[skip] {out}: no timing run {timing}")
        return
    run(cmd, out, out + ".log")


def task1(args) -> None:
    root = os.path.join(args.results, "task1")
    jobs = []
    for name in args.workloads:
        file, extra = WORKLOADS[name]
        wl = os.path.join(args.data, file)
        if not os.path.exists(wl):
            print(f"[skip] {name}: {wl} missing (build it first)")
            continue
        for pol in TASK1_POLICIES:
            jobs.append((name, wl, extra, pol,
                         os.path.join(root, f"{name}_{tag(pol)}")))
    with ThreadPoolExecutor(args.jobs) as ex:
        list(ex.map(lambda j: engine_run(*j, args), jobs))
    for name in args.workloads:
        file, _ = WORKLOADS[name]
        offline_run(os.path.join(args.data, file),
                    os.path.join(root, f"{name}_lru"), OFFLINE_POLICIES,
                    os.path.join(args.results, "offline", f"{name}.json"))


def task2(args) -> None:
    root = os.path.join(args.results, "task2")
    wl = os.path.join(args.data, args.mixed)
    if not os.path.exists(wl):
        sys.exit(f"{wl} missing: build it with build_mixed_workload.py "
                 "(see README_M3.md)")
    extra = ["--max-model-len", "32768"]
    jobs = [("mixed", wl, extra, pol, os.path.join(root, f"mixed_{tag(pol)}"))
            for pol in TASK2_POLICIES]
    with ThreadPoolExecutor(args.jobs) as ex:
        list(ex.map(lambda j: engine_run(*j, args), jobs))
    offline_run(wl, os.path.join(root, "mixed_lru"),
                OFFLINE_POLICIES + ABLATIONS,
                os.path.join(args.results, "offline", "mixed.json"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("task", choices=["task1", "task2"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results/m3")
    ap.add_argument("--workloads", nargs="+", default=list(WORKLOADS),
                    choices=list(WORKLOADS))
    ap.add_argument("--mixed", default="mixed.jsonl",
                    help="Task 2 workload file inside --data")
    ap.add_argument("--cache-tokens", type=int, default=262_144)
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--jobs", type=int, default=2,
                    help="engine runs in parallel (each uses ~1 core)")
    args = ap.parse_args()
    task1(args) if args.task == "task1" else task2(args)


if __name__ == "__main__":
    main()
