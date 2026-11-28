"""Milestone 3 engine runs: Task 1 (best eviction policy for each workload)
and Task 2 (best policy for the mixed workload).

    python milestone3/run.py task1 [--workloads chat agent ...] [--policies LRU WARD]
    python milestone3/run.py task2
    python milestone3/run.py offline        # capacity sweeps incl. Belady
    python milestone3/analyze.py m3-results

Every engine run uses the same KV cache (--cache-tokens, default 256K tokens)
and block size 16; only the eviction policy changes, as the handout asks.
Each case starts its own simulator server through milestone2/run.py's
run_case, so caching, scheduling and measurement are Milestone 2's. Results:
    <out>/task1/<workload>_<policy>/   cache.jsonl, requests.json, config.json
    <out>/task2/mixed_<policy>/
    <out>/offline/<workload>.json
A case whose requests.json exists is skipped, so the runner can be stopped
and resumed. The engine runs in real time: Bailian and CC-Bench carry real
timestamps and tool delays, and the simulated GPU step time is what makes
those delays comparable to the time a request spends being served.
"""

import argparse
import asyncio
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "milestone3"))

from milestone2.run import run_case  # noqa: E402
import offline  # noqa: E402
import prepare  # noqa: E402

# name -> (workload file in --data-dir, session rate per second, mean think
# time in seconds). The rate and think time only apply to sessions and turns
# without timing of their own (ShareGPT has none; AgentBank has think_mean;
# CC-Bench has delays; Bailian and the mix have arrival times).
WORKLOADS = {
    "chat": ("sharegpt_multi.jsonl", 2.0, 10.0),
    "agent": ("agentbank.jsonl", 1.0, 10.0),
    "coding": ("ccbench.jsonl", 0.1, 10.0),
    "bailian_chat": ("bailian_chat.jsonl", 1.0, 10.0),
    "bailian_api": ("bailian_api.jsonl", 1.0, 10.0),
    "bailian_think": ("bailian_think.jsonl", 1.0, 10.0),
    "bailian_coder": ("bailian_coder.jsonl", 1.0, 10.0),
}
MIXED = ("mixed.jsonl", 1.0, 10.0)
TASK1_POLICIES = ["LRU", "FIFO", "LFU", "WARD"]
TASK2_POLICIES = ["LRU", "FIFO", "LFU", "WARD", "WARD:cls=infer"]
# Offline sweeps: the same policies at more cache sizes, plus Belady's optimum
# and, for the mix, WARD with one of its parts switched off.
OFFLINE_POLICIES = ["LRU", "FIFO", "LFU", "WARD", "BELADY"]
OFFLINE_ABLATIONS = ["WARD:cls=infer", "WARD:cls=none", "WARD:share=0",
                     "WARD:ghost=0"]
OFFLINE_CAPACITIES = [65_536, 131_072, 262_144, 524_288, 1_048_576]
BLOCK_SIZE = 16


def policy_tag(policy):
    """'WARD:cls=infer' -> 'ward_cls-infer' (safe as a folder name)."""
    return (policy.lower().replace(":", "_").replace(",", "_")
            .replace("=", "-"))


def load_trace(data_dir, app, spec, args):
    file, rate, think_mean = spec
    rows = prepare.read_rows(data_dir / file)
    return prepare.to_trace(rows, app, rate=rate, think_mean=think_mean,
                            seed=args.seed, max_sessions=args.max_sessions,
                            duration=args.duration or None,
                            max_gap=args.max_gap or None)


def time_model_args(args):
    return ["--simulator-step-time", str(args.step_time),
            "--simulator-prefill-time-per-token", str(args.prefill_time),
            "--simulator-decode-time-per-seq", str(args.decode_time)]


async def run_cases(cases, args):
    """cases: list of (path, app, workload spec, policy). One workload at a
    time, so only one trace is in memory; up to --jobs of its cases at once."""
    by_app = {}
    for path, app, spec, policy in cases:
        if (path / "requests.json").exists():
            print(f"[skip] {path}", flush=True)
            continue
        by_app.setdefault((app, spec), []).append((path, policy))

    for (app, spec), todo in by_app.items():
        trace = load_trace(args.data_dir, app, spec, args)
        slots = asyncio.Semaphore(args.jobs)

        async def one(path, policy):
            async with slots:
                if path.exists():
                    shutil.rmtree(path)  # an interrupted run; start it again
                print(f"[run ] {path}", flush=True)
                await run_case(path, trace, "multi", 8.0, BLOCK_SIZE, policy,
                               num_blocks=args.cache_tokens // BLOCK_SIZE,
                               server_args=time_model_args(args), timeout=None)
                print(f"[done] {path}", flush=True)

        await asyncio.gather(*(one(path, policy) for path, policy in todo))
        del trace


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=["task1", "task2", "offline"])
    parser.add_argument("--data-dir", type=Path, default=REPO / "data")
    parser.add_argument("--out", type=Path, default=REPO / "m3-results")
    parser.add_argument("--workloads", nargs="+", choices=sorted(WORKLOADS),
                        default=list(WORKLOADS), help="task1 / offline workloads")
    parser.add_argument("--policies", nargs="+",
                        help="eviction policies (default depends on the task)")
    parser.add_argument("--cache-tokens", type=int, default=262_144,
                        help="KV cache size in tokens for every engine run")
    parser.add_argument("--jobs", type=int, default=1,
                        help="cases to run at once; CPU contention shifts "
                        "timing, so use 1 for final numbers")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-sessions", type=int,
                        help="replay only the first N sessions of each "
                        "workload (quick checks; not for final numbers)")
    parser.add_argument("--duration", type=float, default=120.0,
                        help="measurement window per workload in seconds: only "
                        "requests the trace sends in this window (each workload "
                        "keeps its arrival rate); 0 = the whole trace")
    parser.add_argument("--max-gap", type=float, default=30.0,
                        help="cap on think times and tool delays within a "
                        "session, in seconds; 0 = no cap")
    # Simulated GPU time of one engine step (rough numbers for a 0.5B model).
    parser.add_argument("--step-time", type=float, default=0.008)
    parser.add_argument("--prefill-time", type=float, default=5e-5,
                        help="seconds per prompt token computed")
    parser.add_argument("--decode-time", type=float, default=1e-4,
                        help="seconds per decoding sequence per step")
    args = parser.parse_args()
    if args.cache_tokens < prepare.DEFAULT_CONTEXT:
        parser.error(f"--cache-tokens must hold one {prepare.DEFAULT_CONTEXT}-token request")

    if args.task == "offline":
        jobs = [(app, WORKLOADS[app], args.out / "task1" / f"{app}_lru")
                for app in args.workloads]
        jobs.append(("mixed", MIXED, args.out / "task2" / "mixed_lru"))
        for app, spec, timing in jobs:
            if not (timing / "requests.json").exists():
                print(f"[skip] {app}: run its LRU engine case first ({timing})")
                continue
            policies = args.policies or (OFFLINE_POLICIES + (
                OFFLINE_ABLATIONS if app == "mixed" else []))
            trace = load_trace(args.data_dir, app, spec, args)
            out = args.out / "offline" / f"{app}.json"
            offline.sweep(trace, timing, OFFLINE_CAPACITIES, policies,
                          BLOCK_SIZE, out)
        return

    if args.task == "task1":
        policies = args.policies or TASK1_POLICIES
        cases = [(args.out / "task1" / f"{app}_{policy_tag(policy)}", app,
                  WORKLOADS[app], policy)
                 for app in args.workloads for policy in policies]
    else:
        policies = args.policies or TASK2_POLICIES
        cases = [(args.out / "task2" / f"mixed_{policy_tag(policy)}", "mixed",
                  MIXED, policy) for policy in policies]
    asyncio.run(run_cases(cases, args))


if __name__ == "__main__":
    main()
