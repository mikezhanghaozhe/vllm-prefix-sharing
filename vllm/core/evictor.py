import enum
import heapq
import math
import random
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple


class EvictionPolicy(enum.Enum):
    """Enum for eviction policy used by make_evictor to instantiate the correct
       Evictor subclass.
    """
    LRU = enum.auto()
    FIFO = enum.auto()
    LFU = enum.auto()
    # Milestone 3, Task 2 (workload-aware; workload comes from the request ID)
    ONESHOT = enum.auto()   # evict API blocks never reused yet first, then LRU
    FASTAGE = enum.auto()   # never-reused API blocks age 32x faster, then LRU
    LECAR3 = enum.auto()    # LeCaR over LRU, LFU and ONESHOT
    LECAR = enum.auto()     # plain LeCaR over LRU and LFU (no workload tag)


class Evictor(ABC):
    """The Evictor subclasses should be used by the BlockAllocator class to
    handle eviction of freed Blocks.
    """


    def admit(self, block_id: int, content_hash: int) -> None:
        """Observe admission of a new full block (the hash is for LeCaR3's
        ghost lists)."""

    def hit(self, block_id: int) -> None:
        """Observe reuse of a block by a new request."""

    @abstractmethod
    def __init__(self):
        pass

    @abstractmethod
    def __contains__(self, block_id: int) -> bool:
        pass

    @abstractmethod
    def evict(self) -> Tuple[int, int]:
        """Runs the eviction algorithm and returns the evicted block's
        content hash along with physical block id along with physical block id
        """
        pass

    @abstractmethod
    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float):
        """Adds block to the evictor, making it a candidate for eviction"""
        pass

    def update(self, block_id: int, last_accessed: float):
        """Update the access time for policies that use recency."""

    @abstractmethod
    def remove(self, block_id: int):
        """Remove a given block id from the cache."""
        pass

    @property
    @abstractmethod
    def num_blocks(self) -> int:
        pass


class BlockMetaData:
    """Data structure for storing key data describe cached block, so that
    evitor could use to make its decision which one to choose for eviction

    Here we use physical block id as the dict key, as there maybe several
    blocks with the same content hash, but their physical id is unique.
    """

    def __init__(self, content_hash: int, num_hashed_tokens: int,
                 last_accessed: float):
        self.content_hash = content_hash
        self.num_hashed_tokens = num_hashed_tokens
        self.last_accessed = last_accessed


class LRUEvictor(Evictor):
    """Evicts in a least-recently-used order using the last_accessed timestamp
    that's recorded in the Block. If there are multiple blocks with
    the same last_accessed time, then the one with the largest num_hashed_tokens
    will be evicted. If two blocks each have the lowest last_accessed time and
    highest num_hashed_tokens value, then one will be chose arbitrarily
    """

    # CLEANUP_THRESHOLD determines the maximum allowable size of the priority
    # queue relative to the free table size. When this threshold is exceeded,
    # a cleanup operation is triggered to reduce memory usage.
    CLEANUP_THRESHOLD = 50

    def __init__(self):
        self.free_table: Dict[int, BlockMetaData] = {}
        self.priority_queue = []

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.free_table

    def evict(self) -> Tuple[int, int]:
        if len(self.free_table) == 0:
            raise ValueError("No usable cache memory left")

        while self.priority_queue:
            # We do not remove outdated entries from the priority queue at the
            # time of updating the last_accessed timestamp. Instead, outdated
            # entries are filtered out here during eviction. Outdated entries
            # would either not in the free table, or have older last accessed
            # time.
            last_accessed, _, block_id, content_hash = heapq.heappop(
                self.priority_queue)
            if (block_id in self.free_table and
                    self.free_table[block_id].last_accessed == last_accessed):
                self.free_table.pop(block_id)
                return block_id, content_hash

        raise ValueError("No usable cache memory left")

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float):
        self.free_table[block_id] = BlockMetaData(content_hash,
                                                  num_hashed_tokens,
                                                  last_accessed)
        heapq.heappush(
            self.priority_queue,
            (last_accessed, -num_hashed_tokens, block_id, content_hash))
        self._cleanup_if_necessary()

    def update(self, block_id: int, last_accessed: float):
        self.free_table[block_id].last_accessed = last_accessed

    def _cleanup_if_necessary(self):
        if len(self.priority_queue) > LRUEvictor.CLEANUP_THRESHOLD * len(
                self.free_table):
            self._cleanup()

    def _cleanup(self):
        new_priority_queue: List[Tuple[float, int, int, int]] = []

        for block_id, block in self.free_table.items():
            new_priority_queue.append(
                (block.last_accessed, -block.num_hashed_tokens, block_id,
                 block.content_hash))
        heapq.heapify(new_priority_queue)

        self.priority_queue = new_priority_queue

    def remove(self, block_id: int):
        if block_id not in self.free_table:
            raise ValueError(
                "Attempting to remove block that's not in the evictor")
        self.free_table.pop(block_id)

    @property
    def num_blocks(self) -> int:
        return len(self.free_table)


class RankedEvictor(Evictor):
    """Rank free blocks by admission order (FIFO) or hit count (LFU).

    LFU ties go to the deepest block (most hashed tokens), then admission
    order. FIFO evicts strictly by admission order."""

    def __init__(self, policy: EvictionPolicy):
        self.policy = policy
        self.candidates: Dict[int, int] = {}
        self.ranks: Dict[int, Tuple[int, int]] = {}
        self.depth: Dict[int, int] = {}
        self.next_order = 0

    def admit(self, block_id: int, content_hash: int) -> None:
        self.ranks[block_id] = (0, self.next_order)
        self.next_order += 1

    def hit(self, block_id: int) -> None:
        if self.policy == EvictionPolicy.LFU:
            hits, order = self.ranks[block_id]
            self.ranks[block_id] = (hits + 1, order)

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.candidates

    def evict(self) -> Tuple[int, int]:
        if not self.candidates:
            raise ValueError("No usable cache memory left")

        block_id = min(self.candidates, key=self._rank)
        del self.ranks[block_id]
        self.depth.pop(block_id, None)
        return block_id, self.candidates.pop(block_id)

    def _rank(self, block_id: int):
        hits, order = self.ranks[block_id]
        if self.policy == EvictionPolicy.LFU:
            # Like LRUEvictor, evict the deepest block on ties so the rest of
            # the prefix stays usable.
            return (hits, -self.depth[block_id], order)
        return (hits, order)

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float):
        # LFU breaks ties with the token count; only LRU uses the access time.
        self.candidates[block_id] = content_hash
        self.depth[block_id] = num_hashed_tokens

    def remove(self, block_id: int):
        self.candidates.pop(block_id)
        self.depth.pop(block_id, None)

    @property
    def num_blocks(self) -> int:
        return len(self.candidates)


class WorkloadEvictor(Evictor):
    """Milestone 3 policies. Each cached block remembers its workload (from the
    request that created it) and how many new requests reused it.

    ONESHOT: free API blocks never reused yet go first, then LRU.
    FASTAGE: the same, but such a block goes first only once FAST_AGE x its idle
        time exceeds the idle time of the oldest other free block (a grace
        period that adapts to cache pressure).
    LECAR: LeCaR (HotStorage '18) choosing between LRU and LFU (uses no tag).
    LECAR3: LeCaR choosing among LRU, LFU and ONESHOT. Each
        expert keeps a ghost list of the hashes it evicted; when such a hash is
        cached again, that expert's weight drops.
    Ties go to the deepest block, as in LRUEvictor. Heaps use lazy deletion.
    """

    FAST_AGE = 32.0
    LEARNING_RATE = 0.45

    def __init__(self, policy: EvictionPolicy):
        self.policy = policy
        self.candidates: Dict[int, Tuple[int, float, int, int]] = {}  # id -> (hash, last, depth, version)
        self.meta: Dict[int, List] = {}   # id -> [workload, hits, admission order]
        self.version = 0
        self.order = 0
        self.heaps: Dict[str, list] = {"oneshot": [], "rest": [], "lru": [], "lfu": []}
        self.experts = (["LRU", "LFU"] if policy == EvictionPolicy.LECAR
                        else ["LRU", "LFU", "ONESHOT"])
        self.weights = {e: 1 / len(self.experts) for e in self.experts}
        self.learned = policy in (EvictionPolicy.LECAR, EvictionPolicy.LECAR3)
        self.ghosts: Dict[str, Dict[int, int]] = {e: {} for e in self.experts}
        self.evictions = 0
        self.rng = random.Random(0)

    def admit(self, block_id: int, content_hash: int) -> None:
        from vllm.core.block.common import cache_owner_workload
        self.meta[block_id] = [cache_owner_workload(), 0, self.order]
        self.order += 1
        if self.learned:
            capacity = max(1, len(self.meta))   # cached blocks, about the cache size
            for name, ghost in self.ghosts.items():
                if content_hash in ghost:
                    age = self.evictions - ghost.pop(content_hash)
                    discount = 0.005 ** (1 / capacity)
                    self.weights[name] *= math.exp(-self.LEARNING_RATE * discount ** age)
            total = sum(self.weights.values())
            self.weights = {k: v / total for k, v in self.weights.items()}

    def hit(self, block_id: int) -> None:
        self.meta[block_id][1] += 1

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.candidates

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float):
        self.version += 1
        self.candidates[block_id] = (content_hash, last_accessed,
                                     num_hashed_tokens, self.version)
        workload, hits, order = self.meta[block_id]
        entry = (last_accessed, -num_hashed_tokens, self.version, block_id)
        oneshot = workload == "api" and hits == 0
        heapq.heappush(self.heaps["oneshot" if oneshot else "rest"], entry)
        if self.learned:
            heapq.heappush(self.heaps["lru"], entry)
            heapq.heappush(self.heaps["lfu"],
                           (hits, -num_hashed_tokens, order, self.version, block_id))

    def remove(self, block_id: int):
        self.candidates.pop(block_id)

    def _head(self, name):
        heap = self.heaps[name]
        while heap:
            block_id, version = heap[0][-1], heap[0][-2]
            if block_id in self.candidates and self.candidates[block_id][3] == version:
                return heap[0]
            heapq.heappop(heap)
        return None

    def _oneshot_pick(self, fast_age):
        oneshot, rest = self._head("oneshot"), self._head("rest")
        if oneshot is None or rest is None:
            return oneshot or rest
        if fast_age is None:
            return oneshot
        now = time.time()
        return oneshot if fast_age * (now - oneshot[0]) >= now - rest[0] else rest

    def evict(self) -> Tuple[int, int]:
        if not self.candidates:
            raise ValueError("No usable cache memory left")
        if self.policy == EvictionPolicy.ONESHOT:
            entry = self._oneshot_pick(None)
        elif self.policy == EvictionPolicy.FASTAGE:
            entry = self._oneshot_pick(self.FAST_AGE)
        else:
            name = self.rng.choices(self.experts, [self.weights[e] for e in self.experts])[0]
            entry = (self._head("lru") if name == "LRU" else
                     self._head("lfu") if name == "LFU" else self._oneshot_pick(None))
        block_id = entry[-1]
        content_hash = self.candidates.pop(block_id)[0]
        del self.meta[block_id]
        if self.learned:
            ghost = self.ghosts[name]
            ghost[content_hash] = self.evictions
            if len(ghost) > max(1, len(self.meta)):
                ghost.pop(next(iter(ghost)))
        self.evictions += 1
        return block_id, content_hash

    @property
    def num_blocks(self) -> int:
        return len(self.candidates)


def make_evictor(eviction_policy: EvictionPolicy) -> Evictor:
    if eviction_policy == EvictionPolicy.LRU:
        return LRUEvictor()
    if eviction_policy in (EvictionPolicy.FIFO, EvictionPolicy.LFU):
        return RankedEvictor(eviction_policy)
    if eviction_policy in (EvictionPolicy.ONESHOT, EvictionPolicy.FASTAGE,
                           EvictionPolicy.LECAR3, EvictionPolicy.LECAR):
        return WorkloadEvictor(eviction_policy)
    raise ValueError(f"Unknown cache eviction policy: {eviction_policy}")
