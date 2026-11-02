#!/usr/bin/env python3
"""Task 3: sweep cache size, block size and eviction policy.

    python experiments/sweep.py --data data --results results/sweep [--quick]

Runs (each in its own result directory, skipped if summary.json exists so the
sweep can be resumed):
  * cache size   capacities x {lru, lfu, fifo} x {single, multi}  (block 16)
  * block size   {8, 16, 32, 64, 128} x {single, multi}           (LRU, fixed
                 capacity in TOKENS, so only the granularity changes)
  * baseline     prefix caching off, per workload
Extra arguments after `--` are forwarded to run_experiment.py, e.g.
    python experiments/sweep.py ... -- --time-scale 4 --rate 2
"""
import argparse
import itertools
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

CAPACITIES = [65_536, 131_072, 262_144, 524_288, 1_048_576, 2_097_152,
              8_388_608]
QUICK_CAPACITIES = [65_536, 262_144, 1_048_576, 8_388_608]
BLOCK_SIZES = [8, 16, 32, 64, 128]
POLICIES = ["lru", "lfu", "fifo"]
FIXED_CAPACITY = 524_288  # tokens, used for the block size sweep


def run(name, workload, out_root, extra, **kw):
    out = os.path.join(out_root, name)
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] {name}")
        return
    cmd = [sys.executable, os.path.join(HERE, "run_experiment.py"),
           "--workload", workload, "--out", out]
    for k, v in kw.items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            cmd.append(flag)
        elif v is not False and v is not None:
            cmd += [flag, str(v)]
    cmd += extra
    print("[run ]", name, flush=True)
    subprocess.run(cmd, check=False)


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results/sweep")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)

    wl = {"single": os.path.join(args.data, "sharegpt_single.jsonl"),
          "multi": os.path.join(args.data, "sharegpt_multi.jsonl")}
    caps = QUICK_CAPACITIES if args.quick else CAPACITIES
    for w, path in wl.items():
        run(f"{w}_nocache", path, args.results, extra, no_prefix_caching=True,
            cache_tokens=FIXED_CAPACITY)
    for w, cap, pol in itertools.product(wl, caps, POLICIES):
        run(f"{w}_cap{cap}_{pol}_bs16", wl[w], args.results, extra,
            cache_tokens=cap, eviction_policy=pol, block_size=16)
    for w, bs in itertools.product(wl, BLOCK_SIZES):
        run(f"{w}_cap{FIXED_CAPACITY}_lru_bs{bs}", wl[w], args.results, extra,
            cache_tokens=FIXED_CAPACITY, eviction_policy="lru", block_size=bs)


if __name__ == "__main__":
    main()
