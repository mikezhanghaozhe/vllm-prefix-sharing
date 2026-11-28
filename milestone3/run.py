"""Run the Milestone 3 experiments with Milestone 2's run_case.

    python milestone3/run.py profile OUT TRACE...
    python milestone3/run.py task1 OUT --memory GIB TRACE...
    python milestone3/run.py task2 OUT --memory GIB [GIB ...] --params PARAMS.json MIX

Every case replays all turns with block size 16. A case whose requests.json
exists is skipped, so an interrupted run can be resumed.
"""
import argparse
import asyncio
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "milestone2"))
from run import run_case  # noqa: E402

POLICIES = ["LRU", "FIFO", "LFU"]


def load(path):
    trace = json.loads(Path(path).read_text(encoding="utf-8"))
    tag = trace["conversations"][0]["turns"][0]["request_id"].split("@", 1)[0]
    return tag, trace


async def run(cases):
    for path, trace, memory, policy in cases:
        if (path / "requests.json").exists():
            continue
        if path.exists():  # an interrupted case: start it again
            shutil.rmtree(path)
        print(f"Running {path}", flush=True)
        await run_case(path, trace, "multi", memory, 16, policy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="kind", required=True)
    profile = sub.add_parser("profile")
    task1 = sub.add_parser("task1")
    task2 = sub.add_parser("task2")
    for p in (profile, task1, task2):
        p.add_argument("output", type=Path)
        p.add_argument("traces", nargs="+", type=Path)
    task1.add_argument("--memory", type=float, required=True)
    task2.add_argument("--memory", type=float, nargs="+", required=True)
    task2.add_argument("--params", type=Path, required=True)
    args = parser.parse_args()
    cases = []
    if args.kind == "profile":
        # Near-unlimited reference runs: each workload's own reuse behaviour.
        for path in args.traces:
            tag, trace = load(path)
            cases.append((args.output / "profile" / tag, trace, 8.0, "LRU"))
    elif args.kind == "task1":
        for path in args.traces:
            tag, trace = load(path)
            cases += [(args.output / "task1" / f"{tag}_{policy}", trace,
                       args.memory, policy) for policy in POLICIES]
    else:
        # Read only by the WORKLOAD policy; run_case passes os.environ on.
        os.environ["VLLM_PREFIX_WORKLOAD_PARAMS"] = str(args.params.resolve())
        _, trace = load(args.traces[0])
        cases += [(args.output / "task2" / f"mem{memory:g}_{policy}", trace,
                   memory, policy)
                  for memory in args.memory for policy in POLICIES + ["WORKLOAD"]]
    asyncio.run(run(cases))


if __name__ == "__main__":
    main()
