"""Offline prefix-cache simulator for quick policy experiments (seconds per run
instead of minutes on the engine).

It mimics vLLM's prefix cache at the block level:
- a request's full prompt blocks are looked up by chained hash; the hit is the
  longest cached prefix (the metric M2 measures);
- blocks of running requests can't be evicted; a free cached block is evicted
  only when a new block needs a slot;
- when a request finishes, the blocks filled while decoding are cached too
  (full blocks of prompt + response: like the engine, a block completed by the
  final response token is cached), and all its blocks become evictable.
Block hashes are computed exactly like vLLM's, so they match the engine's
cache.jsonl. Checked against the engine on all 18 Task 1 cases (3 workloads x
LRU/FIFO/LFU x 2 cache sizes): every mean hit fraction within 0.008.
Timing: first turns at arrival_s; a follow-up think_s after the previous
answer; each answer takes SERVICE_S (the engine's median answer time).

Eviction rank (lowest is evicted), matching milestone2's evictors:
  LRU (last access, -depth); FIFO (admission order);
  LFU (prefix hits, -depth, admission order).

    python milestone3/offline.py TRACE.json [TRACE.json ...] --blocks 1365 5461
"""
import argparse
import bisect
import heapq
import json
from pathlib import Path
from statistics import mean

BLOCK = 16
SERVICE_S = 0.06

POLICIES = {
    "LRU": lambda b: (b["last"], -b["depth"]),
    "FIFO": lambda b: (b["order"],),
    "LFU": lambda b: (b["hits"], -b["depth"], b["order"]),
    # Task 2 candidates: each changes one thing relative to LRU.
    "ProtectReused": lambda b: (b["hits"] > 0, b["last"], -b["depth"]),
    "APIFirst": lambda b: (b["workload"] != "api", b["last"], -b["depth"]),
    "OneShotAPIFirst": lambda b: (b["workload"] != "api" or b["hits"] > 0,
                                  b["last"], -b["depth"]),
    # Upper bound: evict the block whose next use is furthest in the future.
    "Belady": lambda b: (-b["next"], -b["depth"]),
}


def block_hashes(tokens):
    hashes, parent = [], None
    for i in range(len(tokens) // BLOCK):
        # Same as PrefixCachingBlock.hash_block_tokens, so hashes match the engine's.
        parent = hash((parent is None, parent, *tokens[i * BLOCK:(i + 1) * BLOCK], None))
        hashes.append(parent)
    return hashes


class Cache:
    def __init__(self, capacity, rank, future=None):
        self.capacity, self.rank = capacity, rank
        self.future = future   # Belady only: hash -> sorted start times of requests using it
        self.blocks = {}       # hash -> block state
        self.free = []         # heap of (rank, version, hash) for free blocks
        self.partial = 0       # unfilled blocks held by running requests
        self.order = self.evictions = self.overflow = 0

    def make_room(self):
        while len(self.blocks) + self.partial >= self.capacity:
            while self.free:
                _, version, h = heapq.heappop(self.free)
                b = self.blocks.get(h)
                if b and b["refs"] == 0 and b["version"] == version:
                    del self.blocks[h]
                    self.evictions += 1
                    break
            else:
                self.overflow += 1  # everything is in use; the engine would wait
                return

    def acquire(self, hashes, now, workload, count_hits, first_depth=1):
        hit = 0
        while hit < len(hashes) and hashes[hit] in self.blocks:
            hit += 1
        for i, h in enumerate(hashes):
            b = self.blocks.get(h)
            if b is None:
                self.make_room()
                b = self.blocks[h] = {"refs": 0, "hits": 0, "order": self.order,
                                      "depth": first_depth + i, "version": 0, "workload": workload}
                self.order += 1
            elif i < hit and count_hits:
                b["hits"] += 1
            b["refs"] += 1
            b["last"] = now
        return hit

    def release(self, hashes, now):
        for h in hashes:
            b = self.blocks[h]
            b["refs"] -= 1
            b["last"] = now
            if b["refs"] == 0:
                if self.future is not None:
                    times = self.future.get(h, ())
                    j = bisect.bisect_right(times, now)
                    b["next"] = times[j] if j < len(times) else float("inf")
                b["version"] += 1
                heapq.heappush(self.free, (self.rank(b), b["version"], h))


def simulate(conversations, capacity, rank, future=None):
    cache = Cache(capacity, rank, future)
    events, rows, seq = [], [], 0
    for conv in conversations:
        heapq.heappush(events, (conv["turns"][0]["arrival_s"], seq, "start", conv, 0))
        seq += 1
    while events:
        now, _, kind, conv, i = heapq.heappop(events)
        turn = conv["turns"][i]
        prompt = turn["prompt_token_ids"]
        workload = turn["request_id"].split("-")[0]
        prompt_hashes = block_hashes(prompt)
        partial = 1 if len(prompt) % BLOCK else 0
        if kind == "start":
            hit = cache.acquire(prompt_hashes, now, workload, True)
            if partial:
                cache.make_room()
                cache.partial += 1
            rows.append({"request_id": turn["request_id"], "start_s": now,
                         "hashes": prompt_hashes,
                         "workload": workload, "prompt_tokens": len(prompt),
                         "cached_tokens": hit * BLOCK})
            heapq.heappush(events, (now + SERVICE_S, seq, "finish", conv, i))
        else:
            full = block_hashes(prompt + turn["response_token_ids"])
            extra = full[len(prompt_hashes):]
            cache.acquire(extra, now, workload, False, len(prompt_hashes) + 1)
            cache.release(prompt_hashes + extra, now)
            cache.partial -= partial
            if i + 1 < len(conv["turns"]):
                nxt = conv["turns"][i + 1]
                start = now + nxt["think_s"] if "think_s" in nxt else max(now, nxt["arrival_s"])
                heapq.heappush(events, (start, seq, "start", conv, i + 1))
        seq += 1
    return rows, cache


def future_accesses(conversations, capacity):
    """Start times of the requests that use each prompt block. Start times don't
    depend on the eviction policy (fixed answer time), so one LRU pass gives them."""
    rows, _ = simulate(conversations, capacity, POLICIES["LRU"])
    future = {}
    for r in rows:
        for h in r["hashes"]:
            future.setdefault(h, []).append(r["start_s"])
    return {h: sorted(t) for h, t in future.items()}


def run(conversations, capacity, policy):
    future = future_accesses(conversations, capacity) if policy == "Belady" else None
    return simulate(conversations, capacity, POLICIES[policy], future)


def summarize(rows):
    return {"requests": len(rows),
            "mean_hit_fraction": mean(r["cached_tokens"] / r["prompt_tokens"] for r in rows),
            "token_hit_rate": (sum(r["cached_tokens"] for r in rows)
                               / sum(r["prompt_tokens"] for r in rows))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--blocks", type=int, nargs="+", default=[1365, 5461])
    parser.add_argument("--policies", nargs="+", default=list(POLICIES))
    args = parser.parse_args()
    print("trace,blocks,policy,scope,requests,mean_hit_fraction,token_hit_rate,evictions,overflow")
    for path in args.traces:
        conversations = json.loads(path.read_text())["conversations"]
        name = path.name.removesuffix("-trace.json")
        for blocks in args.blocks:
            for policy in args.policies:
                rows, cache = run(conversations, blocks, policy)
                scopes = {"all": rows}
                workloads = sorted({r["workload"] for r in rows})
                if len(workloads) > 1:
                    scopes.update({w: [r for r in rows if r["workload"] == w] for w in workloads})
                for scope, part in scopes.items():
                    s = summarize(part)
                    print(f"{name},{blocks},{policy},{scope},{s['requests']},"
                          f"{s['mean_hit_fraction']:.4f},{s['token_hit_rate']:.4f},"
                          f"{cache.evictions},{cache.overflow}")


if __name__ == "__main__":
    main()
