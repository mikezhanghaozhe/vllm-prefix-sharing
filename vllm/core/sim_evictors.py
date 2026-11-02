"""Eviction policies for the prefix cache study (M2 Task 3, M3).

vLLM's PrefixCachingBlockAllocator keeps blocks whose reference count dropped
to zero in an *evictor*. When it needs a free block it calls evictor.evict().
Upstream only ships LRU. This module provides drop-in evictors with the same
interface (add / remove / update / evict / __contains__ / num_blocks):

    lru   evict the block accessed least recently (vLLM's default order: oldest
          last_accessed first, ties broken by the longest hashed prefix so the
          tail of a chain goes before its head)
    lfu   evict the block with the fewest hits since it was created (ties: LRU)
    fifo  evict the block that was inserted into the cache first, regardless of
          how often / how recently it was used

and `install()` swaps them in by replacing `make_evictor` inside
vllm.core.block.prefix_caching_block, so no upstream file has to be edited.
Every evictor reports evictions to the PrefixCacheTracker.

The evictors are duck-typed on purpose (they do not subclass vllm's Evictor ABC)
so a different set of abstract methods upstream cannot break instantiation.
"""
import heapq
import itertools
import time
from typing import Any, Dict, List, Optional, Tuple

try:  # vLLM is not needed to unit test this module
    from vllm.logger import init_logger
    logger = init_logger(__name__)
except ImportError:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)

# Set by install(); evictors report evictions to it and LFU/FIFO read the
# per-block hit count / creation time from it.
_tracker: Optional[Any] = None


class _Entry:
    __slots__ = ("content_hash", "num_hashed_tokens", "last_accessed",
                 "version")

    def __init__(self, content_hash: int, num_hashed_tokens: int,
                 last_accessed: float, version: int) -> None:
        self.content_hash = content_hash
        self.num_hashed_tokens = num_hashed_tokens
        self.last_accessed = last_accessed
        self.version = version


class _HeapEvictor:
    """Priority-queue evictor; subclasses only define `_priority`."""

    name = "base"

    def __init__(self) -> None:
        self.free_table: Dict[int, _Entry] = {}
        self._heap: List[Tuple[tuple, int, int]] = []
        self._versions = itertools.count()
        # Fallbacks when no tracker is installed.
        self._reuse: Dict[int, int] = {}
        self._first_seen: Dict[int, float] = {}

    # --- policy -----------------------------------------------------------
    def _priority(self, e: _Entry) -> tuple:
        raise NotImplementedError

    def _freq(self, content_hash: int) -> int:
        if _tracker is not None:
            life = _tracker.live.get(content_hash)
            if life is not None:
                return life.hits
        return self._reuse.get(content_hash, 0)

    def _created(self, e: _Entry) -> float:
        if _tracker is not None:
            life = _tracker.live.get(e.content_hash)
            if life is not None:
                return life.created
        return self._first_seen.setdefault(e.content_hash, e.last_accessed)

    # --- evictor interface --------------------------------------------------
    def __contains__(self, block_id: int) -> bool:
        return block_id in self.free_table

    # Rebuild the heap when stale entries (from update / remove / re-add)
    # outnumber live ones by this factor, like vLLM's LRUEvictor does.
    CLEANUP_THRESHOLD = 4

    def _push(self, block_id: int, e: _Entry) -> None:
        e.version = next(self._versions)
        heapq.heappush(self._heap, (self._priority(e), e.version, block_id))
        if len(self._heap) > self.CLEANUP_THRESHOLD * max(
                len(self.free_table), 64):
            self._cleanup()

    def _cleanup(self) -> None:
        self._heap = [(p, v, b) for p, v, b in self._heap
                      if b in self.free_table
                      and self.free_table[b].version == v]
        heapq.heapify(self._heap)

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float) -> None:
        e = _Entry(content_hash, num_hashed_tokens, last_accessed, -1)
        self.free_table[block_id] = e
        self._push(block_id, e)

    def update(self, block_id: int, last_accessed: float) -> None:
        e = self.free_table[block_id]
        e.last_accessed = last_accessed
        self._push(block_id, e)

    def remove(self, block_id: int) -> None:
        if block_id not in self.free_table:
            raise ValueError(
                "Attempting to remove block that's not in the evictor")
        e = self.free_table.pop(block_id)
        # The block is going back into use: that is one reuse.
        self._reuse[e.content_hash] = self._reuse.get(e.content_hash, 0) + 1

    def evict(self) -> Tuple[int, int]:
        while self._heap:
            _, version, block_id = heapq.heappop(self._heap)
            e = self.free_table.get(block_id)
            if e is None or e.version != version:
                continue  # stale heap entry
            del self.free_table[block_id]
            self._reuse.pop(e.content_hash, None)
            self._first_seen.pop(e.content_hash, None)
            if _tracker is not None:
                _tracker.on_evict(e.content_hash, time.time())
            return block_id, e.content_hash
        raise ValueError("No usable cache memory left")

    @property
    def num_blocks(self) -> int:
        return len(self.free_table)


class LRUEvictor(_HeapEvictor):
    name = "lru"

    def _priority(self, e: _Entry) -> tuple:
        return (e.last_accessed, -e.num_hashed_tokens)


class LFUEvictor(_HeapEvictor):
    name = "lfu"

    def _priority(self, e: _Entry) -> tuple:
        return (self._freq(e.content_hash), e.last_accessed,
                -e.num_hashed_tokens)


class FIFOEvictor(_HeapEvictor):
    name = "fifo"

    def _priority(self, e: _Entry) -> tuple:
        return (self._created(e), -e.num_hashed_tokens)


POLICIES = {"lru": LRUEvictor, "lfu": LFUEvictor, "fifo": FIFOEvictor}


def install(policy: str, tracker: Optional[Any] = None) -> None:
    """Make every PrefixCachingBlockAllocator created from now on use `policy`.

    Must run in the process that builds the scheduler (the engine process),
    before the scheduler is created; SimulatorExecutor does this in
    _init_executor, which LLMEngine runs before it builds the schedulers."""
    global _tracker
    policy = policy.lower()
    if policy not in POLICIES:
        raise ValueError(f"Unknown eviction policy {policy!r}; choose from "
                         f"{sorted(POLICIES)}")
    _tracker = tracker
    from vllm.core.block import prefix_caching_block as pcb
    if not hasattr(pcb, "make_evictor"):
        raise RuntimeError(
            "vllm.core.block.prefix_caching_block has no make_evictor; patch "
            "PrefixCachingBlockAllocator.__init__ to build "
            "sim_evictors.POLICIES[policy]() instead.")
    evictor_cls = POLICIES[policy]
    pcb.make_evictor = lambda *args, **kwargs: evictor_cls()
    logger.info("Prefix cache eviction policy: %s", policy)
