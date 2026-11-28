import enum
import heapq
import json
import math
import os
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
    WORKLOAD = enum.auto()


class Evictor(ABC):
    """The Evictor subclasses should be used by the BlockAllocator class to
    handle eviction of freed Blocks.
    """


    def admit(self, block_id: int) -> None:
        """Observe admission of a new full block."""

    def hit(self, block_id: int) -> None:
        """Observe reuse of a block by a new request."""

    def tag(self, block_id: int, workload: str) -> None:
        """Observe which workload last used a block (before it is freed)."""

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

    def admit(self, block_id: int) -> None:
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


def workload_of(request_id: str) -> str:
    """'cmpl-chat@12-3-0' -> 'chat'; untagged requests -> 'default'."""
    name = request_id.removeprefix("cmpl-")
    return name.split("@", 1)[0] if "@" in name else "default"


class WorkloadAwareEvictor(Evictor):
    """Per-workload LRU queues; only each queue's head is compared, so an
    eviction costs O(#workloads). The head's probability of being reused soon
    is p_w * exp(-idle / m_w), an exponential reuse-time model per workload
    (as in KVCache@ATC'25), with p_w and m_w read from the JSON file named by
    VLLM_PREFIX_WORKLOAD_PARAMS. The least likely head is evicted. Within a
    workload the order is exactly vLLM's LRU (oldest, then deepest first), so
    with a single workload this evictor is LRU."""

    def __init__(self):
        path = os.environ.get("VLLM_PREFIX_WORKLOAD_PARAMS")
        self.params: Dict[str, Dict[str, float]] = {}
        if path:
            with open(path) as f:
                self.params = json.load(f)
        # Unknown workloads are kept rather than evicted first.
        self.default = {"reuse_prob": 1.0, "mean_reuse_s": max(
            (p["mean_reuse_s"] for p in self.params.values()), default=60.0)}
        self.workload: Dict[int, str] = {}
        self.free_table: Dict[int, BlockMetaData] = {}
        self.queue_of: Dict[int, str] = {}
        self.queues: Dict[str, list] = {}
        self._clock = time.time  # the scheduler stamps time.time()

    def tag(self, block_id: int, workload: str) -> None:
        self.workload[block_id] = workload

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.free_table

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float):
        w = self.workload.get(block_id, "default")
        self.free_table[block_id] = BlockMetaData(content_hash,
                                                  num_hashed_tokens,
                                                  last_accessed)
        self.queue_of[block_id] = w
        heapq.heappush(self.queues.setdefault(w, []),
                       (last_accessed, -num_hashed_tokens, block_id))

    def update(self, block_id: int, last_accessed: float):
        block = self.free_table[block_id]
        block.last_accessed = last_accessed
        heapq.heappush(self.queues[self.queue_of[block_id]],
                       (last_accessed, -block.num_hashed_tokens, block_id))

    def remove(self, block_id: int):
        if block_id not in self.free_table:
            raise ValueError(
                "Attempting to remove block that's not in the evictor")
        self.free_table.pop(block_id)
        self.queue_of.pop(block_id)

    def evict(self) -> Tuple[int, int]:
        if not self.free_table:
            raise ValueError("No usable cache memory left")
        now = self._clock()
        best = None
        for w, queue in self.queues.items():
            # Drop stale entries (block reused, re-queued or updated).
            while queue and not (queue[0][2] in self.free_table
                                 and self.queue_of[queue[0][2]] == w
                                 and self.free_table[queue[0][2]].last_accessed
                                 == queue[0][0]):
                heapq.heappop(queue)
            if not queue:
                continue
            last_accessed, neg_tokens, block_id = queue[0]
            p = self.params.get(w, self.default)
            idle = now - last_accessed
            key = (p["reuse_prob"] * math.exp(-idle / p["mean_reuse_s"]),
                   -idle, neg_tokens)
            if best is None or key < best[0]:
                best = (key, w)
        block_id = heapq.heappop(self.queues[best[1]])[2]
        self.queue_of.pop(block_id)
        return block_id, self.free_table.pop(block_id).content_hash

    @property
    def num_blocks(self) -> int:
        return len(self.free_table)


def make_evictor(eviction_policy: EvictionPolicy) -> Evictor:
    if eviction_policy == EvictionPolicy.LRU:
        return LRUEvictor()
    if eviction_policy in (EvictionPolicy.FIFO, EvictionPolicy.LFU):
        return RankedEvictor(eviction_policy)
    if eviction_policy == EvictionPolicy.WORKLOAD:
        return WorkloadAwareEvictor()
    raise ValueError(f"Unknown cache eviction policy: {eviction_policy}")
