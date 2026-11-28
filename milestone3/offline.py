"""Offline prefix-cache simulator: every policy at many cache sizes, plus
Belady's optimum, on the timing of a real engine run.

An engine run takes minutes; this replays the same requests through a model
of vLLM's prefix cache in seconds. It is also the only way to run Belady's
policy (evict the block whose next use is furthest away), which needs the
future and so gives an upper bound for any real policy.

Model of vLLM v0 prefix caching:
  * a block is the chained hash of its 16 tokens and every token before it;
    a request hits the longest run of cached blocks from its first block;
  * when a request arrives its prompt blocks are pinned (reused if cached,
    else computed); while it decodes, each block of prompt + response
    (minus the last token, as in the engine) is cached and pinned when it
    fills, at a steady rate between the request's start and finish; when it
    finishes all its blocks are released to the evictable pool;
  * every running request also holds one partly filled block, which takes a
    slot but is never cached;
  * the cache holds `capacity` blocks; a new block takes a free slot or
    evicts a pool block chosen by the policy; if every block is pinned the
    new block is not cached (counted as overflow).
Requests start when the engine scheduled their prefill in the timing run
(so queueing under memory pressure is kept), prefill is instantaneous and
nothing is preempted, so hit rates differ a little from the engine's;
sweep() reports the difference for LRU. At other cache sizes the queueing
of the timing run is reused, which is an approximation.

Policies follow vllm/core/evictor.py:
  LRU     (time freed, deepest first)
  FIFO    admission order
  LFU     (hits by new requests, deepest first, admission order)
  WARD    per-class LRU heads scored by vllm/core/ward.py (options as in
          "WARD:cls=infer")
  BELADY  furthest next use, deepest first
"""

import bisect
import heapq
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from vllm.core import ward as W  # noqa: E402  (pure Python)

INF = float("inf")


class Req:
    __slots__ = ("idx", "conv", "wl", "t0", "t1", "plen", "rlen", "prompt",
                 "resp")

    def __init__(self, idx, conv, wl, t0, t1, plen, prompt, resp, rlen=0):
        self.idx, self.conv, self.wl = idx, conv, wl
        self.t0, self.t1, self.plen, self.rlen = t0, t1, plen, rlen
        self.prompt, self.resp = prompt, resp  # block hashes

    def fill_times(self, block_size):
        """When each block in self.resp fills: decoding computes one token
        per step at a steady rate from t0 to t1."""
        span = self.t1 - self.t0
        steps = max(self.rlen - 1, 1)  # tokens whose KV is computed
        n_prompt = len(self.prompt)
        return [self.t0 + span * min(1.0, ((n_prompt + k + 1) * block_size
                                           - self.plen) / steps)
                for k in range(len(self.resp))]


def chain_hashes(tokens, block_size):
    """Hash of every full block, each chained to the one before."""
    out, prev = [], None
    for i in range(len(tokens) // block_size):
        prev = hash((prev, tuple(tokens[i * block_size:(i + 1) * block_size])))
        out.append(prev)
    return out


def load_requests(trace, timing_dir, block_size):
    """Requests of `trace` with (start, finished) times from an engine run;
    requests that run didn't replay are left out.

    A request starts when the engine first scheduled its prefill (the
    "prefill" event in cache.jsonl), not when the client sent it: under
    memory pressure requests queue for seconds, and other requests evict
    their prefixes meanwhile. Runs from before finished_monotonic was
    recorded fall back to the client's send time."""
    timing_dir = Path(timing_dir)
    rows = json.loads((timing_dir / "requests.json").read_text())
    prefill = {}
    log = timing_dir / "cache.jsonl"
    if log.exists() and all("finished_monotonic" in row for row in rows):
        with log.open(encoding="utf-8") as handle:
            for line in handle:
                if '"prefill"' in line:
                    event = json.loads(line)
                    prefill[event["request_id"]] = event["time_s"]
    if prefill:
        times = {row["request_id"]: (prefill[row["request_id"]],
                                     row["finished_monotonic"])
                 for row in rows if row["request_id"] in prefill}
    else:
        times = {row["request_id"]: (row["sent_s"], row["finished_s"])
                 for row in rows}
    reqs = []
    for conv in trace["conversations"]:
        for turn in conv["turns"]:
            key = f"cmpl-{turn['request_id']}-0"
            if key not in times:
                continue
            prompt = turn["prompt_token_ids"]
            computed = prompt + turn["response_token_ids"][:-1]
            hashes = chain_hashes(computed, block_size)
            n_prompt = len(prompt) // block_size
            t0, t1 = times[key]
            reqs.append(Req(len(reqs), conv["source_id"], conv["workload"],
                            t0, t1, len(prompt), hashes[:n_prompt],
                            hashes[n_prompt:],
                            len(turn["response_token_ids"])))
    return reqs


class Block:
    __slots__ = ("ref", "depth", "parent", "wl", "root", "conv", "shared",
                 "order", "t_free", "hits", "cls", "ver")

    def __init__(self, depth, parent, wl, root, conv, order, now):
        self.ref = 0
        self.depth, self.parent = depth, parent
        self.wl, self.root, self.conv = wl, root, conv
        self.shared = False
        self.order = order
        self.t_free = now
        self.hits = 0
        self.cls = None
        self.ver = 0


class Cache:
    """vLLM-like prefix cache with a pluggable eviction policy."""

    def __init__(self, capacity, policy, next_use=None):
        self.capacity = capacity
        self.name, options = W.parse_options(policy)
        if self.name not in ("lru", "fifo", "lfu", "belady", "ward"):
            raise ValueError(f"Unknown policy {policy!r}")
        if self.name == "belady" and next_use is None:
            raise ValueError("BELADY needs next_use")
        if self.name != "ward" and options:
            raise ValueError(f"Policy {policy!r} takes no options")
        self.blocks = {}
        self.pool_heap = []
        self.class_heaps = {}
        self.n_pool = 0
        self.next_use = next_use
        self.evictions = 0
        self.overflow = 0
        self.reserved = 0  # partly filled blocks of running requests
        self._ver = 0  # global, so a stale heap entry never matches
        self._order = 0
        self.roots = W.RootClasses()
        if self.name == "ward":
            opts = W.ward_options(options)
            self.cls_mode = opts["cls"]
            self.split_shared = opts["share"] == "1"
            self.model = W.WardModel(
                max_ghosts=200_000 if opts["ghost"] == "1" else 0)

    # --- policy ------------------------------------------------------------
    def _cls(self, b):
        if self.cls_mode == "tag":
            base = b.wl
        elif self.cls_mode == "infer":
            base = self.roots.classify(b.root)
        else:
            base = "all"
        return (base, b.shared if self.split_shared else False)

    def _priority(self, h, b, now):
        if self.name == "lru":
            return (b.t_free, -b.depth)
        if self.name == "fifo":
            return (b.order,)
        if self.name == "lfu":
            return (b.hits, -b.depth, b.order)
        times = self.next_use.get(h, ())
        i = bisect.bisect_right(times, now)
        return (-(times[i] if i < len(times) else INF), -b.depth)

    def _pool_add(self, h, b, now):
        b.t_free = now
        self.n_pool += 1
        self._ver += 1
        b.ver = self._ver
        if self.name == "ward":
            b.cls = self._cls(b)
            heapq.heappush(self.class_heaps.setdefault(b.cls, []),
                           ((now, -b.depth), b.ver, h))
        else:
            heapq.heappush(self.pool_heap, (self._priority(h, b, now), b.ver, h))

    def _pool_remove(self, b, now):
        """b leaves the pool because a request reuses it."""
        self.n_pool -= 1
        b.ver = -1  # invalidates its heap entry
        if self.name == "ward":
            self.model.on_reuse(b.cls, now - b.t_free)

    def _valid(self, entry):
        b = self.blocks.get(entry[2])
        return b is not None and b.ref == 0 and b.ver == entry[1]

    def _victim(self, now):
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

    def _make_room(self, now):
        """Free one slot, evicting if the cache is full. False if every
        block is pinned."""
        if len(self.blocks) + self.reserved < self.capacity:
            return True
        if self.n_pool == 0:
            return False
        del self.blocks[self._victim(now)]
        self.n_pool -= 1
        self.evictions += 1
        return True

    def _insert(self, h, depth, parent, req, root, now):
        if not self._make_room(now):
            self.overflow += 1
            return None
        if parent is None:
            self.roots.observe(h)
        self._order += 1
        b = Block(depth, parent, req.wl, root, req.conv, self._order, now)
        self.blocks[h] = b
        if self.name == "ward":
            self.model.on_recreate(h, now)
        return b

    # --- requests ----------------------------------------------------------
    def arrive(self, req, now):
        """-> (hit blocks, run state passed to decode() and finish())."""
        hit, contiguous = 0, True
        pinned = []
        tail = self._make_room(now)  # the request's partly filled block
        self.reserved += tail
        root = req.prompt[0] if req.prompt else None
        parent = None
        for depth, h in enumerate(req.prompt):
            b = self.blocks.get(h)
            if b is not None:
                if contiguous:
                    hit += 1
                    b.hits += 1
                    if depth == 0:
                        self.roots.observe(h)
                    if b.conv != req.conv:
                        b.shared = True
                if b.ref == 0:
                    self._pool_remove(b, now)
            else:
                contiguous = False
                b = self._insert(h, depth, parent, req, root, now)
            if b is not None:
                b.ref += 1
                pinned.append(h)
            parent = h
        return hit, {"pinned": pinned, "done": 0, "tail": tail}

    def decode(self, req, state, upto, now):
        """Blocks req.resp[:upto] have filled: cache and pin the new ones."""
        root = req.prompt[0] if req.prompt else (req.resp[0] if req.resp else None)
        pinned = state["pinned"]
        for k in range(state["done"], upto):
            h = req.resp[k]
            parent = req.resp[k - 1] if k else (req.prompt[-1] if req.prompt else None)
            b = self.blocks.get(h)
            if b is None:
                b = self._insert(h, len(req.prompt) + k, parent, req, root, now)
            elif b.ref == 0:
                self._pool_remove(b, now)
            if b is not None:
                b.ref += 1
                pinned.append(h)
        state["done"] = max(state["done"], upto)

    def finish(self, req, state, now):
        self.decode(req, state, len(req.resp), now)
        self.reserved -= state["tail"]
        for h in state["pinned"]:
            b = self.blocks.get(h)
            if b is None:
                continue
            b.ref -= 1
            if b.ref == 0:
                self._pool_add(h, b, now)


def next_use_index(reqs):
    """Block hash -> sorted arrival times of the requests whose prompt has it."""
    idx = defaultdict(list)
    for req in sorted(reqs, key=lambda r: r.t0):
        for h in req.prompt:
            idx[h].append(req.t0)
    return idx


def simulate(reqs, capacity, policy, block_size, next_use=None):
    cache = Cache(capacity, policy, next_use)
    # At the same time: finishes (free blocks), then arrivals, then decode
    # steps. finish() adds any blocks a decode event hasn't yet, so a
    # request's own events can't come out of order.
    FINISH, ARRIVE, DECODE = 0, 1, 2
    events = []
    for req in reqs:
        events.append((req.t0, ARRIVE, req.idx, 0))
        events.append((req.t1, FINISH, req.idx, 0))
        for k, t in enumerate(req.fill_times(block_size)):
            events.append((t, DECODE, req.idx, k + 1))
    events.sort()
    running = {}
    hit_tokens = defaultdict(float)
    prompt_tokens = defaultdict(float)
    started = set()

    def start(req, t):
        started.add(req.idx)
        hit, running[req.idx] = cache.arrive(req, t)
        hit_tokens[req.wl] += hit * block_size
        prompt_tokens[req.wl] += req.plen

    for t, kind, i, upto in events:
        req = reqs[i]
        if kind == ARRIVE:
            if i not in started:
                start(req, t)
        elif kind == DECODE:
            if i in running:
                cache.decode(req, running[i], upto, t)
        else:
            if i not in started:  # finished at the instant it started
                start(req, t)
            cache.finish(req, running.pop(i), t)
    total = sum(prompt_tokens.values())
    out = {"policy": policy, "capacity_blocks": capacity,
           "capacity_tokens": capacity * block_size,
           "token_hit_rate": sum(hit_tokens.values()) / max(total, 1),
           "evictions": cache.evictions, "overflow": cache.overflow,
           "by_workload": {wl: hit_tokens[wl] / max(prompt_tokens[wl], 1)
                           for wl in sorted(prompt_tokens)}}
    if cache.name == "ward":
        out["ward_stats"] = dict(cache.model.stats)
    return out


def engine_hit_rate(run_dir):
    """Token hit rate of an engine run, from its prefill events."""
    hits = prompt = 0
    with open(Path(run_dir) / "cache.jsonl", encoding="utf-8") as handle:
        for line in handle:
            event = json.loads(line)
            if event["event"] == "prefill":
                hits += len(event["hits"]) * event["block_size"]
                prompt += event["prompt_tokens"]
    return hits / max(prompt, 1)


def sweep(trace, timing_dir, capacities, policies, block_size, out):
    """Every policy at every capacity (in tokens) on `trace`, timed by the
    engine run in `timing_dir`; writes a JSON file to `out`."""
    reqs = load_requests(trace, timing_dir, block_size)
    if not reqs:
        raise ValueError(f"No request of the trace was replayed in {timing_dir}")
    names = [W.parse_options(p)[0] for p in policies]
    next_use = next_use_index(reqs) if "belady" in names else None
    results = []
    for capacity in capacities:
        for policy in policies:
            res = simulate(reqs, max(1, capacity // block_size), policy,
                           block_size, next_use)
            results.append(res)
            print(f"{trace['app']:<14} {capacity:>9} tokens {policy:<16} "
                  f"hit {res['token_hit_rate']:.4f} evictions {res['evictions']}",
                  flush=True)
    # Check the model against the engine at the engine's own cache size.
    config = json.loads((Path(timing_dir) / "config.json").read_text())
    engine_blocks = config.get("num_gpu_blocks")
    validation = None
    if engine_blocks:
        offline_lru = simulate(reqs, engine_blocks, "lru", block_size)
        validation = {"capacity_blocks": engine_blocks,
                      "engine_lru": engine_hit_rate(timing_dir),
                      "offline_lru": offline_lru["token_hit_rate"]}
        print(f"{trace['app']}: engine LRU {validation['engine_lru']:.4f}, "
              f"offline LRU {validation['offline_lru']:.4f}", flush=True)
    unlimited = simulate(reqs, 1 << 62, "lru", block_size)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({
        "app": trace["app"], "timing": str(timing_dir), "block_size": block_size,
        "requests": len(reqs), "unlimited_hit_rate": unlimited["token_hit_rate"],
        "validation": validation, "results": results}, indent=1))
