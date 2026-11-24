#!/usr/bin/env python3
"""Mix several workloads into one request stream (Milestone 3, Task 2).

One server, one KV cache, several applications: requests of different
workloads arrive interleaved and compete for the same cache. No request is
changed; each keeps its workload tag, its session structure and its own
per-request timing (think time, tool delays, trace timestamps).

    python experiments/build_mixed_workload.py \
        --component chat=data/sharegpt_multi.jsonl:1.0 \
        --component agent=data/agentbank.jsonl:1.0 \
        --component coding=data/ccbench.jsonl:0.05 \
        --component bailian_api=data/bailian_api.jsonl \
        --duration 600 --out data/mixed.jsonl

--component name=path[:rate]
    rate = sessions per second, for workloads without timestamps: their
    sessions start as a Poisson process at that rate, in file order, until
    --duration. Workloads with timestamps (Bailian) keep them; give no rate.
    Requests without a "workload" tag get `name`.
"""
import argparse
import os
import random
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from workload_common import describe, read_jsonl, write_jsonl  # noqa: E402


def parse_component(spec: str) -> Tuple[str, str, Optional[float]]:
    name, _, rest = spec.partition("=")
    path, rate = rest, None
    head, sep, tail = rest.rpartition(":")
    if sep:
        try:
            rate = float(tail)
            path = head
        except ValueError:
            pass
    if not name or not path:
        raise ValueError(f"bad --component {spec!r}; want name=path[:rate]")
    return name, path, rate


def mix(components: List[Tuple[str, List[Dict[str, Any]], Optional[float]]],
        duration: float, seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    sessions: List[Tuple[float, str, List[Dict[str, Any]]]] = []
    for name, rows, rate in components:
        convs: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            convs[r["conv_id"]].append(r)
        order = sorted(convs, key=lambda c: (
            min(r.get("arrival_time", 0.0) for r in convs[c]), c))
        t = 0.0
        for cid in order:
            turns = sorted(convs[cid], key=lambda r: r["turn"])
            if "arrival_time" in turns[0]:
                start = float(turns[0]["arrival_time"])
            else:
                if not rate:
                    raise ValueError(f"component {name!r} has no timestamps; "
                                     "give it a rate (name=path:rate)")
                t += rng.expovariate(rate)
                start = t
            if start >= duration:
                if "arrival_time" in turns[0]:
                    continue
                break
            sessions.append((start, name, turns))
    sessions.sort(key=lambda s: s[0])
    out: List[Dict[str, Any]] = []
    for gid, (start, name, turns) in enumerate(sessions):
        for i, r in enumerate(turns):
            r = dict(r)
            r["conv_id"] = gid
            r.setdefault("workload", name)
            if i == 0:
                r["arrival_time"] = round(start, 3)
            out.append(r)
    return out


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--component", action="append", required=True)
    ap.add_argument("--duration", type=float, default=600.0,
                    help="sessions starting later than this are dropped (s)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    comps = []
    for spec in args.component:
        name, path, rate = parse_component(spec)
        comps.append((name, read_jsonl(path), rate))
    out = mix(comps, args.duration, args.seed)
    write_jsonl(args.out, out)
    describe("mixed", out)
    for wl in sorted({r["workload"] for r in out}):
        describe(f"  {wl}", [r for r in out if r["workload"] == wl])


if __name__ == "__main__":
    main()
