#!/usr/bin/env python3
"""Offline prefix-cache simulator (Milestone 3).

The engine runs (run_experiment.py) are the ground truth but take minutes
each. This simulator replays the same requests, with the same timing,
through a model of vLLM's prefix cache in seconds, so every policy can be
compared at many capacities, and it can run the one policy the engine
cannot: Belady's offline optimum, which needs to know the future.

Model of the cache (vLLM v0 prefix caching)
  * a block is identified by the chained hash of its 16 tokens and every
    token before it; a request hits the longest run of cached blocks from
    block 0;
  * at arrival the request's prompt blocks are pinned (reused or computed);
    when it finishes, the blocks filled while decoding are added and all of
    its blocks are released into the evictable pool;
  * the cache holds `capacity` blocks, pinned + evictable; a new block takes
    a free slot or evicts a pool block chosen by the policy (if every block
    is pinned the new block is not cached: counted as overflow).
  Prefill is instantaneous and there is no preemption, so the hit rates
  differ slightly from the engine's; `validate` reports the difference for
  LRU.

Timing comes from an engine run of the same workload (client.jsonl: send
time and end-to-end latency of every request, times the run's time scale),
so offline policies see exactly the arrival / completion order of that run.

Policies: lru, fifo, lfu, belady, ward[:options] (vllm/core/ward.py).

    python experiments/offline_cache_sim.py --workload data/agentbank.jsonl \
        --timing results/m3/task1/agentbank_lru \
        --capacities 65536 131072 262144 --policies lru lfu fifo belady ward \
        --out results/m3/offline/agentbank.json
"""
import argparse
import bisect
import heapq
import json
import os
import random
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from vllm.core import ward as W  # noqa: E402  (pure Python, no vLLM deps)

INF = float("inf")


class Req:
    __slots__ = ("idx", "conv", "turn", "wl", "t0", "t1", "plen", "prompt",
                 "resp")

    def __init__(self, idx, conv, turn, wl, t0, t1, plen, prompt, resp):
        self.idx, self.conv, self.turn, self.wl = idx, conv, turn, wl
        self.t0, self.t1, self.plen = t0, t1, plen
        self.prompt, self.resp = prompt, resp  # block hashes


def chain_hashes(tokens: Sequence[int], bs: int,
                 n_full: Optional[int] = None) -> List[int]:
    n = len(tokens) // bs if n_full is None else n_full
    out, prev = [], None
    for i in range(n):
        prev = hash((prev, tuple(tokens[i * bs:(i + 1) * bs])))
        out.append(prev)
    return out


def load_requests(workload: str, timing: Optional[str], bs: int,
                  rate: float = 2.0, think_mean: float = 10.0,
                  seed: int = 0) -> List[Req]:
    """Requests with block hashes and (t_arrive, t_done) in simulated
    seconds. With `timing` = an engine run directory, times come from its
    client log; otherwise from a contention-free model of the client."""
    rows = []
    with open(workload) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    times: Dict[Tuple[int, int], Tuple[float, float]] = {}
    if timing:
        with open(os.path.join(timing, "config.json")) as f:
            S = float(json.load(f).get("time_scale", 1.0))
        recs = [json.loads(l) for l in open(os.path.join(timing,
                                                         "client.jsonl"))]
        recs = [r for r in recs if r.get("status") == 200]
        base = min(r["t_send"] for r in recs)
        for r in recs:
            t0 = (r["t_send"] - base) * S
            times[(r["conv_id"], r["turn"])] = (t0, t0 + r["e2e"] * S)
    else:
        times = synthetic_timing(rows, rate, think_mean, seed)
    reqs: List[Req] = []
    for r in rows:
        key = (r["conv_id"], r["turn"])
        if key not in times:
            continue  # failed / not replayed in the timing run
        p = r["prompt_token_ids"]
        full = p + r["response_token_ids"]
        ph = chain_hashes(full, bs, len(p) // bs)
        allh = chain_hashes(full, bs)
        reqs.append(Req(len(reqs), r["conv_id"], r["turn"],
                        r.get("workload") or "-", times[key][0],
                        times[key][1], len(p), ph, allh[len(ph):]))
    return reqs


def synthetic_timing(rows, rate, think_mean, seed, step=0.008,
                     per_token=5e-5) -> Dict[Tuple[int, int],
                                             Tuple[float, float]]:
    """Client timing without a server: Poisson session starts (or the
    trace's), the per-request gaps of client_simulator.gap_before, and a
    service time of prefill + one step per output token."""
    from client_simulator import gap_before
    rng = random.Random(seed)
    convs = defaultdict(list)
    for r in rows:
        convs[r["conv_id"]].append(r)
    out, t = {}, 0.0
    for cid in sorted(convs):
        turns = sorted(convs[cid], key=lambda r: r["turn"])
        t += rng.expovariate(rate)
        now = turns[0].get("arrival_time", t)
        crng = random.Random(rng.random())
        for i, r in enumerate(turns):
            if i:
                now += gap_before(r, think_mean, crng)
                now = max(now, r.get("arrival_time", now))
            done = (now + step * (1 + len(r["response_token_ids"])) +
                    per_token * len(r["prompt_token_ids"]))
            out[(cid, r["turn"])] = (now, done)
            now = done
    return out


# ---------------------------------------------------------------- cache


class Block:
    __slots__ = ("ref", "depth", "parent", "nchild", "wl", "root", "conv",
                 "shared", "t_created", "t_free", "hits", "cls", "ver")

    def __init__(self, depth, parent, wl, root, conv, now):
        self.ref = 0
        self.depth, self.parent = depth, parent
        self.nchild = 0
        self.wl, self.root, self.conv = wl, root, conv
        self.shared = False
        self.t_created = self.t_free = now
        self.hits = 0
        self.cls = None
        self.ver = 0


class Cache:
    """vLLM-like prefix cache with a pluggable eviction policy."""

    def __init__(self, capacity: int, policy: str,
                 next_use: Optional[Dict[int, List[float]]] = None,
                 seed: int = 0) -> None:
        self.capacity = capacity
        self.name, opts = W.parse_options(policy)
        self.blocks: Dict[int, Block] = {}
        self.pool_heap: List[Tuple[tuple, int, int]] = []
        self.class_heaps: Dict[Any, List[Tuple[tuple, int, int]]] = {}
        self.n_pool = 0
        self.next_use = next_use
        self.evictions = 0
        self.overflow = 0
        self._ver = 0  # global, so a stale heap entry never matches a
        # block that was evicted and computed again
        self.roots = W.RootClasses()
        if self.name == "ward":
            o = W.ward_options(opts)
            self.cls_mode = o["cls"]
            self.split_shared = o["share"] == "1"
            self.model = W.WardModel(
                max_ghosts=200_000 if o["ghost"] == "1" else 0)
        elif self.name not in ("lru", "fifo", "lfu", "belady"):
            raise ValueError(f"unknown policy {policy!r}")
        if self.name == "belady" and next_use is None:
            raise ValueError("belady needs next_use")

    # --- policy hooks ------------------------------------------------------
    def _cls(self, b: Block):
        if self.cls_mode == "tag":
            base = b.wl
        elif self.cls_mode == "infer":
            base = self.roots.classify(b.root)
        else:
            base = "all"
        return (base, b.shared if self.split_shared else False)

    def _priority(self, h: int, b: Block, now: float) -> tuple:
        if self.name == "lru":
            return (b.t_free, -b.depth)
        if self.name == "fifo":
            return (b.t_created, -b.depth)
        if self.name == "lfu":
            return (b.hits, b.t_free, -b.depth)
        # belady: evict the block whose next use is furthest away
        times = self.next_use.get(h, ())
        i = bisect.bisect_right(times, now)
        nxt = times[i] if i < len(times) else INF
        return (-nxt, -b.depth)

    def _pool_add(self, h: int, b: Block, now: float) -> None:
        b.t_free = now
        self.n_pool += 1
        self._ver += 1
        b.ver = self._ver
        if self.name == "ward":
            # same order as the engine's WARDEvictor: per-class LRU heaps
            b.cls = self._cls(b)
            heapq.heappush(self.class_heaps.setdefault(b.cls, []),
                           ((now, -b.depth), b.ver, h))
        else:
            heapq.heappush(self.pool_heap,
                           (self._priority(h, b, now), b.ver, h))

    def _pool_remove(self, h: int, b: Block, now: float) -> None:
        """b leaves the pool because it is reused."""
        self.n_pool -= 1
        b.ver = -1  # invalidates its heap entry
        if self.name == "ward":
            self.model.on_reuse(b.cls, now - b.t_free)

    def _valid(self, entry) -> bool:
        b = self.blocks.get(entry[2])
        return b is not None and b.ref == 0 and b.ver == entry[1]

    def _victim(self, now: float) -> int:
        if self.name == "ward":
            heads = {}
            for cls in list(self.class_heaps):
                heap = self.class_heaps[cls]
                while heap and not self._valid(heap[0]):
                    heapq.heappop(heap)
                if heap:
                    heads[cls] = heap[0][0]
                else:
                    del self.class_heaps[cls]
            cls = W.pick_class(heads, self.model, now)
            _, _, h = heapq.heappop(self.class_heaps[cls])
            b = self.blocks[h]
            self.model.on_evict(cls, now - b.t_free, h, b.t_free)
            return h
        while True:
            entry = heapq.heappop(self.pool_heap)
            if self._valid(entry):
                return entry[2]

    def _evict_one(self, now: float) -> bool:
        if self.n_pool == 0:
            return False
        h = self._victim(now)
        b = self.blocks.pop(h)
        self.n_pool -= 1
        self.evictions += 1
        if b.parent is not None and b.parent in self.blocks:
            p = self.blocks[b.parent]
            p.nchild = max(0, p.nchild - 1)
        return True

    def _insert(self, h: int, depth: int, parent: Optional[int], wl, root,
                conv, now: float) -> Optional[Block]:
        if len(self.blocks) >= self.capacity and not self._evict_one(now):
            self.overflow += 1
            return None
        b = Block(depth, parent, wl, root, conv, now)
        self.blocks[h] = b
        if parent is not None and parent in self.blocks:
            self.blocks[parent].nchild += 1
        if self.name == "ward":
            self.model.on_recreate(h, now)
        return b

    # --- requests ------------------------------------------------------------
    def arrive(self, r: Req, now: float) -> Tuple[int, List[int]]:
        """-> (hit blocks, hashes pinned for the request)."""
        hit, contiguous = 0, True
        pinned: List[int] = []
        root = r.prompt[0] if r.prompt else None
        if root is not None:
            self.roots.observe(root)
        parent = None
        for i, h in enumerate(r.prompt):
            b = self.blocks.get(h)
            if b is not None:
                if contiguous:
                    hit += 1
                    b.hits += 1
                    if b.conv != r.conv:
                        b.shared = True
                if b.ref == 0:
                    self._pool_remove(h, b, now)
            else:
                contiguous = False
                b = self._insert(h, i, parent, r.wl, root, r.conv, now)
            if b is not None:
                b.ref += 1
                pinned.append(h)
            parent = h
        return hit, pinned

    def finish(self, r: Req, pinned: List[int], now: float) -> None:
        root = r.prompt[0] if r.prompt else (r.resp[0] if r.resp else None)
        parent = r.prompt[-1] if r.prompt else None
        depth = len(r.prompt)
        for h in r.resp:
            b = self.blocks.get(h)
            if b is None:
                b = self._insert(h, depth, parent, r.wl, root, r.conv, now)
            elif b.ref == 0:
                self._pool_remove(h, b, now)
            if b is not None:
                b.ref += 1
                pinned.append(h)
            parent = h
            depth += 1
        for h in pinned:
            b = self.blocks.get(h)
            if b is None:
                continue
            b.ref -= 1
            if b.ref == 0:
                self._pool_add(h, b, now)


def next_use_index(reqs: List[Req]) -> Dict[int, List[float]]:
    idx: Dict[int, List[float]] = defaultdict(list)
    for r in sorted(reqs, key=lambda r: r.t0):
        for h in r.prompt:
            idx[h].append(r.t0)
    return idx


def simulate(reqs: List[Req], capacity: int, policy: str, bs: int,
             next_use=None, seed: int = 0) -> Dict[str, Any]:
    cache = Cache(capacity, policy, next_use, seed)
    events = []
    for r in reqs:
        events.append((r.t0, 1, r.idx))
        events.append((r.t1, 0, r.idx))  # done before an arrival at same t
    events.sort()
    pinned: Dict[int, List[int]] = {}
    hit_tok = defaultdict(float)
    tot_tok = defaultdict(float)
    for t, kind, i in events:
        r = reqs[i]
        if kind == 1:
            hit, pins = cache.arrive(r, t)
            pinned[i] = pins
            hit_tok[r.wl] += hit * bs
            tot_tok[r.wl] += r.plen
        else:
            cache.finish(r, pinned.pop(i, []), t)
    total_hit = sum(hit_tok.values())
    total = sum(tot_tok.values())
    out = {"policy": policy, "capacity_blocks": capacity,
           "capacity_tokens": capacity * bs,
           "token_hit_rate": total_hit / max(total, 1),
           "evictions": cache.evictions, "overflow": cache.overflow,
           "by_workload": {w: {"token_hit_rate": hit_tok[w] / max(tot_tok[w],
                                                                   1),
                               "prompt_tokens": tot_tok[w]}
                           for w in sorted(tot_tok)}}
    if cache.name == "ward":
        out["ward_stats"] = dict(cache.model.stats)
    return out


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--workload", required=True)
    ap.add_argument("--timing", default=None,
                    help="engine run directory whose client.jsonl gives the "
                    "timing (default: synthetic timing)")
    ap.add_argument("--capacities", type=int, nargs="+", required=True,
                    help="cache capacities in tokens")
    ap.add_argument("--policies", nargs="+",
                    default=["lru", "fifo", "lfu", "belady", "ward"])
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--rate", type=float, default=2.0)
    ap.add_argument("--think-mean", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    bs = args.block_size
    reqs = load_requests(args.workload, args.timing, bs, args.rate,
                         args.think_mean, args.seed)
    nu = next_use_index(reqs) if "belady" in args.policies else None
    unlimited = simulate(reqs, 1 << 62, "lru", bs)
    results = []
    for cap in args.capacities:
        for pol in args.policies:
            res = simulate(reqs, max(1, cap // bs), pol, bs, nu, args.seed)
            results.append(res)
            print(f"cap {cap:>9} {pol:<22} hit {res['token_hit_rate']:.4f} "
                  f"evict {res['evictions']:>8} overflow {res['overflow']}",
                  flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"workload": os.path.basename(args.workload),
                   "timing": args.timing, "block_size": bs,
                   "n_requests": len(reqs),
                   "unlimited_hit_rate": unlimited["token_hit_rate"],
                   "unlimited_by_workload": unlimited["by_workload"],
                   "results": results}, f, indent=1)
    print(f"unlimited cache: {unlimited['token_hit_rate']:.4f}; "
          f"wrote {args.out}")


if __name__ == "__main__":
    main()
