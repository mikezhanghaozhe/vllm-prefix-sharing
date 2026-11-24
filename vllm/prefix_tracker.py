"""Prefix-sharing measurement layer for the trace-driven simulator (M2).

vLLM's prefix cache identifies a KV block by a *content hash* that chains the
hash of the previous block with the tokens of the current block. The tracker
recomputes exactly the same chain (it calls PrefixCachingBlock.hash_block_tokens)
for every prompt the simulated engine runs, so it can follow each cached block
through its life without touching vLLM's block allocator:

    create  -> the block is computed for the first time
    hit     -> a later request reuses it (prefix cache hit)
    evict   -> the evictor drops it (reported by vllm/core/sim_evictors.py)

Everything is appended to a JSONL file (one compact event per line) so the
numbers survive however the server process is stopped. Event types:

    {"e":"meta","block_size":16,"t":...}
    {"e":"r","t","id","conv","turn","plen","cached","nb","hb","live"[,"w"]}
        one per request, at its first prefill step. cached = tokens served
        from the prefix cache, nb = full prompt blocks, hb = hit blocks,
        live = number of cached blocks currently tracked (cache occupancy),
        w = workload tag of the trace entry (M3, only when present).
    {"e":"c","t","l","i","k"[,"x":1][,"w"]}
        block lifetime `l` created at block index `i` of a sequence of
        conversation `k` (x=1: implicit, the allocator hit a block the tracker
        had not seen; w = workload of the creating request).
    {"e":"h","t","l","i","g","s"}
        hit on lifetime `l`; g = seconds since the previous access of that
        block (creation or previous hit); s = 1 if the requester belongs to
        the same conversation that created the block.
    {"e":"e","t","l","n"}
        lifetime `l` evicted after n hits.
    {"e":"end", ...counters}
"""
import atexit
import json
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

HashFn = Callable[[bool, Optional[int], List[int]], int]


def _vllm_hash_fn() -> HashFn:
    # Imported lazily so this module can be unit tested without vLLM.
    from vllm.core.block.prefix_caching_block import PrefixCachingBlock
    return PrefixCachingBlock.hash_block_tokens


class _Life:
    """One lifetime of a cached block. Besides the M2 fields it carries what
    the workload-aware evictor (vllm/core/ward.py) needs:
        wl      workload tag of the request that created the block
        root    content hash of block 0 of that request (its system prompt /
                template), used to infer the workload when there is no tag
        parent  content hash of the previous block in the prefix chain
        nchild  number of currently cached blocks whose parent this is
        shared  True once a request of another conversation hit the block
    """
    __slots__ = ("lid", "created", "last_access", "hits", "conv", "wl",
                 "root", "parent", "nchild", "shared")

    def __init__(self, lid: int, now: float, conv: int,
                 wl: Optional[str] = None, root: Optional[int] = None,
                 parent: Optional[int] = None) -> None:
        self.lid = lid
        self.created = now
        self.last_access = now
        self.hits = 0
        self.conv = conv
        self.wl = wl
        self.root = root
        self.parent = parent
        self.nchild = 0
        self.shared = False


class PrefixCacheTracker:

    def __init__(self,
                 block_size: int,
                 path: Optional[str] = None,
                 track_blocks: bool = True,
                 hash_fn: Optional[HashFn] = None) -> None:
        self.block_size = block_size
        self.track_blocks = track_blocks
        self._hash_fn = hash_fn
        # content hash -> lifetime of the block currently cached under it
        self.live: Dict[int, _Life] = {}
        self._next_lid = 0
        self._seen: Set[str] = set()
        # request_id -> {seq_id: (prev block hash, #registered blocks, conv,
        #                         workload, root hash)}
        self._chain: Dict[str, Dict[int, tuple]] = {}
        # M3: callbacks fn(content_hash, now) run whenever a block is created
        # (the WARD evictor uses this for its ghost correction), and how many
        # requests started with each block 0 (workload inference).
        self.create_hooks: List[Callable[[int, float], None]] = []
        from vllm.core.ward import RootClasses
        self.roots = RootClasses()
        self.stats: Dict[str, int] = dict(requests=0,
                                          prompt_tokens=0,
                                          cached_tokens=0,
                                          created=0,
                                          hits=0,
                                          evictions=0,
                                          recomputes=0,
                                          untracked_hits=0,
                                          evict_unknown=0)
        self._lock = threading.Lock()
        self._closed = False
        self._f = open(path, "w") if path else None
        if self._f is not None:
            self._emit({"e": "meta", "block_size": block_size,
                        "t": time.time()})
            threading.Thread(target=self._flush_loop, daemon=True).start()
            atexit.register(self.close)

    # ------------------------------------------------------------- output

    def _emit(self, rec: Dict[str, Any]) -> None:
        if self._f is None or self._closed:
            return
        line = json.dumps(rec, separators=(",", ":"))
        with self._lock:
            self._f.write(line + "\n")

    def _flush_loop(self) -> None:
        while not self._closed:
            time.sleep(0.5)
            self.flush()

    def flush(self) -> None:
        if self._f is None:
            return
        with self._lock:
            if not self._f.closed:
                self._f.flush()

    def close(self) -> None:
        if self._closed or self._f is None:
            return
        self._emit({"e": "end", "t": time.time(), **self.stats})
        self.flush()
        self._closed = True
        with self._lock:
            self._f.close()

    # ------------------------------------------------------------ hashing

    def _hash(self, prev: Optional[int], token_ids: Sequence[int]) -> int:
        if self._hash_fn is None:
            self._hash_fn = _vllm_hash_fn()
        return self._hash_fn(prev is None, prev, list(token_ids))

    # ------------------------------------------------------ block lifetimes

    def _create(self, h: int, now: float, idx: int, conv: int,
                implicit: bool = False, wl: Optional[str] = None,
                root: Optional[int] = None,
                parent: Optional[int] = None) -> _Life:
        life = _Life(self._next_lid, now, conv, wl, root, parent)
        self._next_lid += 1
        self.live[h] = life
        if parent is not None:
            p = self.live.get(parent)
            if p is not None:
                p.nchild += 1
        self.stats["created"] += 1
        rec: Dict[str, Any] = {"e": "c", "t": now, "l": life.lid, "i": idx,
                               "k": conv}
        if implicit:
            rec["x"] = 1
        if wl is not None:
            rec["w"] = wl
        self._emit(rec)
        for hook in self.create_hooks:
            hook(h, now)
        return life

    def root_class(self, root: Optional[int]):
        """Workload class inferred from a request's first block (its system
        prompt / template), see vllm/core/ward.py RootClasses."""
        return self.roots.classify(root)

    def _hit(self, life: _Life, now: float, idx: int, conv: int,
             recompute: bool = False) -> None:
        same = int(conv != -1 and conv == life.conv)
        if conv != -1 and not same:
            life.shared = True
        rec: Dict[str, Any] = {"e": "h", "t": now, "l": life.lid, "i": idx,
                               "g": round(now - life.last_access, 6),
                               "s": same}
        if recompute:
            rec["p"] = 1
        self._emit(rec)
        life.hits += 1
        life.last_access = now
        self.stats["hits"] += 1

    def on_evict(self, content_hash: int, now: Optional[float] = None) -> None:
        """Called by the evictors whenever a cached block is dropped."""
        if not self.track_blocks:
            return
        now = time.time() if now is None else now
        life = self.live.pop(content_hash, None)
        if life is None:
            self.stats["evict_unknown"] += 1
            return
        self.stats["evictions"] += 1
        parent = getattr(life, "parent", None)
        if parent is not None:
            p = self.live.get(parent)
            if p is not None and p.nchild > 0:
                p.nchild -= 1
        self._emit({"e": "e", "t": now, "l": life.lid, "n": life.hits})

    # ------------------------------------------------------------ requests

    def on_prompt_step(self, request_id: str, meta: Optional[dict],
                       seq_datas: Dict[int, Any], num_hit_blocks: int,
                       now: float) -> None:
        """Called on every prefill step. Only the first chunk of a prefill
        (num_computed_tokens == 0) does anything.

        The request's first prefill writes the "r" record. A later prefill
        from scratch is a recompute after preemption: vLLM freed the
        request's blocks and now prefills prompt + generated tokens again,
        hitting and re-creating blocks. Those hits and creations are tracked
        too (flagged "p":1) so `live` stays in sync with the allocator, but
        they do not add a second "r" record."""
        first = next(iter(seq_datas.values()))
        if first.get_num_computed_tokens() != 0:
            return  # a later chunk of a chunked prefill
        recompute = request_id in self._seen
        self._seen.add(request_id)
        meta = meta or {}
        conv = int(meta.get("conv_id", -1))
        turn = int(meta.get("turn", -1))
        wl = meta.get("workload")
        # get_token_ids() = prompt + tokens generated before a preemption.
        tokens = list(first.get_token_ids())
        bs = self.block_size
        n_full = len(tokens) // bs
        hit_blocks = min(num_hit_blocks, n_full)

        root: Optional[int] = None
        if self.track_blocks:
            prev: Optional[int] = None
            for i in range(n_full):
                h = self._hash(prev, tokens[i * bs:(i + 1) * bs])
                if i == 0:
                    root = h
                    if not recompute:
                        self.roots.observe(h)
                life = self.live.get(h)
                if i < hit_blocks:
                    if life is None:
                        # The allocator hit a block we never saw created.
                        self.stats["untracked_hits"] += 1
                        life = self._create(h, now, i, conv, implicit=True,
                                            wl=wl, root=root, parent=prev)
                    self._hit(life, now, i, conv, recompute)
                elif life is None:
                    self._create(h, now, i, conv, wl=wl, root=root,
                                 parent=prev)
                prev = h
            chain = self._chain.setdefault(request_id, {})
            for seq_id in seq_datas:
                chain[seq_id] = (prev, n_full, conv, wl, root)

        if recompute:
            self.stats["recomputes"] += 1
            return
        plen = len(tokens)
        self.stats["requests"] += 1
        self.stats["prompt_tokens"] += plen
        self.stats["cached_tokens"] += hit_blocks * bs
        rec = {"e": "r", "t": now, "id": request_id, "conv": conv,
               "turn": turn, "plen": plen, "cached": hit_blocks * bs,
               "nb": n_full, "hb": hit_blocks, "live": len(self.live)}
        if wl is not None:
            rec["w"] = wl
        self._emit(rec)

    def on_decode_step(self, request_id: str, seq_id: int, seq_data: Any,
                       now: float) -> None:
        """A decode step is about to run for a sequence. Every token in
        seq_data now has a slot in the block table (the scheduler appended
        the last sampled token before this step), so if the length is a
        multiple of the block size, the last block just became full and
        vLLM promoted it to a cached block. This is what lets turn k+1 of a
        conversation hit the response of turn k.

        Registering the block here, rather than when the token completing it
        is sampled, matches vLLM: the final token of a request is never
        written to the block table, so its block is never cached."""
        if not self.track_blocks:
            return
        state = self._chain.get(request_id, {}).get(seq_id)
        if state is None:
            return
        bs = self.block_size
        total = seq_data.get_len()
        if total % bs:
            return
        k = total // bs - 1
        prev, n_reg, conv, wl, root = state
        if n_reg == k + 1:
            return  # already registered
        # get_token_ids() returns vLLM's list without copying; only slice it.
        all_tokens = seq_data.get_token_ids()
        if n_reg != k:  # out of sync: rebuild the chain
            prev = None
            for j in range(k):
                prev = self._hash(prev, all_tokens[j * bs:(j + 1) * bs])
        h = self._hash(prev, all_tokens[k * bs:])
        if h not in self.live:
            self._create(h, now, k, conv, wl=wl,
                         root=root if root is not None else h, parent=prev)
        self._chain[request_id][seq_id] = (h, k + 1, conv, wl,
                                           root if root is not None else h)

    def free_requests(self, request_ids: Sequence[str]) -> None:
        for rid in request_ids:
            self._seen.discard(rid)
            self._chain.pop(rid, None)
