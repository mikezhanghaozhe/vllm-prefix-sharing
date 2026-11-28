"""M3 Task 1: replay each workload under LRU, FIFO and LFU.

Controlled setup: every workload uses the same block size, cache sizes,
context limit and (for workloads without timestamps) the same Poisson rates.
Only the workload and the eviction policy change.

    python milestone3/run_task1.py m3-results-task1
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "milestone2"))
from run import run_case  # noqa: E402

CACHE_SIZES_GIB = [0.25, 1.0]
POLICIES = ["LRU", "FIFO", "LFU"]
BLOCK_SIZE = 16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path,
                        help="Folder with <workload>-trace.json files")
    args = parser.parse_args()

    async def run():
        for trace_path in sorted(args.output.glob("*-trace.json")):
            workload = trace_path.name.removesuffix("-trace.json")
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
            for memory in CACHE_SIZES_GIB:
                for policy in POLICIES:
                    path = args.output / f"{workload}_mem{memory}_{policy.lower()}"
                    if (path / "requests.json").exists():
                        continue  # finished in an earlier run
                    print(f"Running {path}", flush=True)
                    await run_case(path, trace, "multi", memory, BLOCK_SIZE, policy)

    asyncio.run(run())


if __name__ == "__main__":
    main()
