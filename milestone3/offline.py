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
import math
import random
import json
from pathlib import Path
from statistics import mean

BLOCK = 16
SERVICE_S = 0.06

RANKS = {
    "LRU": lambda b: (b["last"], -b["depth"]),
    "FIFO": lambda b: (b["order"],),
    "LFU": lambda b: (b["hits"], -b["depth"], b["order"]),
    # Task 2: OneShotAPIFirst and its two halves (hit count alone, tag alone).
    "ProtectReused": lambda b: (b["hits"] > 0, b["last"], -b["depth"]),
    "APIFirst": lambda b: (b["workload"] != "api", b["last"], -b["depth"]),
    "OneShotAPIFirst": lambda b: (b["workload"] != "api" or b["hits"] > 0,
                                  b["last"], -b["depth"]),
    # Upper bound: evict the block whose next use is furthest in the future.
    "Belady": lambda b: (-b["next"], -b["depth"]),
}


class Ranked:
    """Evict the free block with the lowest static rank (kept in a lazy heap)."""

    def __init__(self, rank):
        self.rank, self.heap = rank, []

    def freed(self, h, b, now):
        heapq.heappush(self.heap, (self.rank(b), b["version"], h))

    def reused(self, h, b, now):
        pass

    def returned(self, h, now):     # a missed block that is in a ghost list
        pass

    def evicted(self, h, b, now):
        pass

    def victim(self, blocks, now):
        return pop_valid(self.heap, blocks)


def pop_valid(heap, blocks):
    """Pop entries until one still describes a free block (lazy deletion)."""
    while heap:
        entry = heapq.heappop(heap)
        b = blocks.get(entry[-1])
        if b and b["refs"] == 0 and b["version"] == entry[-2]:
            return entry[-1]
    return None


class LeCaR:
    """LeCaR (HotStorage '18): two experts, LRU and LFU. Each eviction follows one
    expert, chosen with probability proportional to its weight. Each expert keeps
    a ghost list of what it evicted; when a request misses on a block in an
    expert's ghost list, that expert's weight drops (more if the eviction was
    recent). Learning rate 0.45 and discount 0.005^(1/N) follow the paper."""

    def __init__(self, capacity, seed=0, experts=("LRU", "LFU")):
        self.experts = {e: Ranked(RANKS[e]) for e in experts}
        self.weights = {e: 1 / len(experts) for e in experts}
        self.ghosts = {e: {} for e in experts}
        self.capacity, self.time = capacity, 0
        self.rate, self.discount = 0.45, 0.005 ** (1 / capacity)
        self.rng = random.Random(seed)

    def freed(self, h, b, now):
        for e in self.experts.values():
            e.freed(h, b, now)

    def reused(self, h, b, now):
        pass

    def returned(self, h, now):
        for name, ghost in self.ghosts.items():
            if h in ghost:
                age = self.time - ghost.pop(h)
                self.weights[name] *= math.exp(-self.rate * self.discount ** age)
        total = sum(self.weights.values())
        self.weights = {k: v / total for k, v in self.weights.items()}

    def evicted(self, h, b, now):
        pass

    def victim(self, blocks, now):
        name = self.rng.choices(list(self.weights), list(self.weights.values()))[0]
        h = self.experts[name].victim(blocks, now)
        if h is not None:
            ghost = self.ghosts[name]
            ghost[h] = self.time
            if len(ghost) > self.capacity:
                ghost.pop(next(iter(ghost)))
            self.time += 1
        return h


class FastAge:
    """API blocks that were never reused age k times faster than other blocks:
    evict whichever oldest free block has the larger (scaled) idle time. A grace
    period that adapts to cache pressure (k = 1 is LRU; k -> infinity is
    OneShotAPIFirst). Each group is an LRU heap; a block's group is fixed while
    it is free."""

    def __init__(self, k):
        self.k, self.heaps = k, {"oneshot": [], "rest": []}

    def freed(self, h, b, now):
        group = "oneshot" if b["workload"] == "api" and b["hits"] == 0 else "rest"
        heapq.heappush(self.heaps[group], (b["last"], -b["depth"], b["version"], h))

    def reused(self, h, b, now):
        pass

    def returned(self, h, now):
        pass

    def evicted(self, h, b, now):
        pass

    def victim(self, blocks, now):
        heads = {}
        for group, heap in self.heaps.items():
            while heap:                            # drop stale heads
                b = blocks.get(heap[0][-1])
                if b and b["refs"] == 0 and b["version"] == heap[0][-2]:
                    break
                heapq.heappop(heap)
            if heap:
                heads[group] = heap[0][0]
        if not heads:
            return None
        if len(heads) == 2:
            group = "oneshot" if self.k * (now - heads["oneshot"]) >= now - heads["rest"] else "rest"
        else:
            group = next(iter(heads))
        return heapq.heappop(self.heaps[group])[-1]


def in_any_ghost(policy, h):
    return isinstance(policy, LeCaR) and any(h in g for g in policy.ghosts.values())


def make_policy(name, capacity):
    if name == "LeCaR":
        return LeCaR(capacity)
    if name == "LeCaR3":
        return LeCaR(capacity, experts=("LRU", "LFU", "OneShotAPIFirst"))
    if name.startswith("FastAge"):
        return FastAge(float(name.removeprefix("FastAge")))
    return Ranked(RANKS[name])


POLICIES = [*RANKS, "FastAge8", "FastAge32", "FastAge128", "LeCaR", "LeCaR3"]


def block_hashes(tokens):
    hashes, parent = [], None
    for i in range(len(tokens) // BLOCK):
        # Same as PrefixCachingBlock.hash_block_tokens, so hashes match the engine's.
        parent = hash((parent is None, parent, *tokens[i * BLOCK:(i + 1) * BLOCK], None))
        hashes.append(parent)
    return hashes


class Cache:
    def __init__(self, capacity, policy, future=None):
        self.capacity, self.policy = capacity, policy
        self.future = future   # Belady only: hash -> sorted start times of requests using it
        self.blocks = {}       # hash -> block state
        self.partial = 0       # unfilled blocks held by running requests
        self.order = self.evictions = self.overflow = 0

    def make_room(self, now):
        while len(self.blocks) + self.partial >= self.capacity:
            h = self.policy.victim(self.blocks, now)
            if h is None:
                self.overflow += 1  # everything is in use; the engine would wait
                return
            b = self.blocks.pop(h)
            self.policy.evicted(h, b, now)
            self.evictions += 1

    def acquire(self, hashes, now, workload, count_hits, first_depth=1):
        hit = 0
        while hit < len(hashes) and hashes[hit] in self.blocks:
            hit += 1
        for i, h in enumerate(hashes):
            b = self.blocks.get(h)
            if b is None:
                if in_any_ghost(self.policy, h):
                    self.policy.returned(h, now)
                self.make_room(now)
                b = self.blocks[h] = {"refs": 0, "hits": 0, "order": self.order,
                                      "depth": first_depth + i, "version": 0, "workload": workload}
                self.order += 1
            else:
                if b["refs"] == 0:
                    self.policy.reused(h, b, now)
                if i < hit and count_hits:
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
                self.policy.freed(h, b, now)


def simulate(conversations, capacity, policy, future=None):
    cache = Cache(capacity, make_policy(policy, capacity), future)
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
                cache.make_room(now)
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
    rows, _ = simulate(conversations, capacity, "LRU")
    future = {}
    for r in rows:
        for h in r["hashes"]:
            future.setdefault(h, []).append(r["start_s"])
    return {h: sorted(t) for h, t in future.items()}


def run(conversations, capacity, policy):
    future = future_accesses(conversations, capacity) if policy == "Belady" else None
    return simulate(conversations, capacity, policy, future)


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
