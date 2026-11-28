import enum
import heapq
import itertools
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple

from vllm.core import ward as _ward
from vllm.core.block.common import request_tag


class EvictionPolicy(enum.Enum):
    """Enum for eviction policy used by make_evictor to instantiate the correct
       Evictor subclass.
    """
    LRU = enum.auto()
    FIFO = enum.auto()
    LFU = enum.auto()
    WARD = enum.auto()


class Evictor(ABC):
    """The Evictor subclasses should be used by the BlockAllocator class to
    handle eviction of freed Blocks.
    """

    def admit(self,
              block_id: int,
              content_hash: Optional[int] = None,
              parent_hash: Optional[int] = None,
              owner: Optional[str] = None) -> None:
        """Observe admission of a new full block: its content hash, the hash
        of the previous block in its prefix (None for a prompt's first block)
        and the engine request ID that computed it."""

    def hit(self, block_id: int, owner: Optional[str] = None) -> None:
        """Observe reuse of a block by a new request (`owner`)."""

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
    order. FIFO evicts strictly by admission order.

    Free blocks sit in a heap keyed by their rank. A block's rank only
    changes on a hit, and hits happen while a request holds the block (it is
    not a candidate then), so a candidate's heap entry stays valid; entries
    of blocks that were reused or re-added are skipped lazily."""

    def __init__(self, policy: EvictionPolicy):
        self.policy = policy
        # block_id -> (content_hash, depth, version of its heap entry)
        self.candidates: Dict[int, Tuple[int, int, int]] = {}
        # block_id -> [hits, admission order], for every cached block.
        self.ranks: Dict[int, List[int]] = {}
        self.next_order = 0
        self._heap: List[Tuple[tuple, int, int]] = []
        self._versions = itertools.count()

    def admit(self, block_id: int, content_hash: Optional[int] = None,
              parent_hash: Optional[int] = None,
              owner: Optional[str] = None) -> None:
        self.ranks[block_id] = [0, self.next_order]
        self.next_order += 1

    def hit(self, block_id: int, owner: Optional[str] = None) -> None:
        if self.policy == EvictionPolicy.LFU and block_id in self.ranks:
            self.ranks[block_id][0] += 1
            if block_id in self.candidates:  # not expected; keep heap valid
                content_hash, depth, _ = self.candidates[block_id]
                self._push(block_id, content_hash, depth)

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.candidates

    def _rank(self, block_id: int, depth: int) -> tuple:
        hits, order = self.ranks.get(block_id, (0, -1))
        if self.policy == EvictionPolicy.LFU:
            # Like LRUEvictor, evict the deepest block on ties so the rest of
            # the prefix stays usable.
            return (hits, -depth, order)
        return (hits, order)

    def _push(self, block_id: int, content_hash: int, depth: int) -> None:
        version = next(self._versions)
        self.candidates[block_id] = (content_hash, depth, version)
        heapq.heappush(self._heap,
                       (self._rank(block_id, depth), version, block_id))
        if len(self._heap) > 4 * max(len(self.candidates), 64):
            self._heap = [entry for entry in self._heap
                          if self._is_current(entry)]
            heapq.heapify(self._heap)

    def _is_current(self, entry: Tuple[tuple, int, int]) -> bool:
        candidate = self.candidates.get(entry[2])
        return candidate is not None and candidate[2] == entry[1]

    def evict(self) -> Tuple[int, int]:
        while self._heap:
            entry = heapq.heappop(self._heap)
            if self._is_current(entry):
                block_id = entry[2]
                content_hash, _, _ = self.candidates.pop(block_id)
                self.ranks.pop(block_id, None)
                return block_id, content_hash
        raise ValueError("No usable cache memory left")

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float):
        # LFU breaks ties with the token count; only LRU uses the access time.
        self._push(block_id, content_hash, num_hashed_tokens)

    def remove(self, block_id: int):
        self.candidates.pop(block_id)

    @property
    def num_blocks(self) -> int:
        return len(self.candidates)


class _WardEntry:
    __slots__ = ("content_hash", "depth", "idle_since", "cls", "version")

    def __init__(self, content_hash: int, depth: int, idle_since: float,
                 cls: Any) -> None:
        self.content_hash = content_hash
        self.depth = depth
        self.idle_since = idle_since
        self.cls = cls
        self.version = -1


class WARDEvictor(Evictor):
    """Workload-Aware Reuse-Density eviction (Milestone 3 Task 2); the policy
    itself is in vllm/core/ward.py.

    What it learns from: add() is called when a cached block's last user
    frees it and remove() when a request reuses it, so the time between them
    is the block's reuse gap; evict() reports a block that was never reused.

    What it knows about each cached block (from admit() and hit()):
      * workload: from the ID of the request that computed it (cls=tag), or
        the most frequent first blocks of requests (cls=infer);
      * shared: whether a request of another conversation reused it;
      * its prefix root, for cls=infer.

    Free blocks are kept in one LRU heap per class (ties: deepest block
    first, like LRUEvictor). evict() scores the head of each class and evicts
    the one with the lowest expected reuse density. With one class this is
    exactly LRU."""

    def __init__(self,
                 options: Optional[Dict[str, str]] = None,
                 model: Optional[_ward.WardModel] = None,
                 clock: Callable[[], float] = time.time) -> None:
        opts = _ward.ward_options(options)
        self.cls_mode = opts["cls"]
        self.split_shared = opts["share"] == "1"
        self.model = model or _ward.WardModel(
            max_ghosts=200_000 if opts["ghost"] == "1" else 0)
        self.roots = _ward.RootClasses()
        # vLLM stamps block accesses with time.time().
        self._clock = clock
        # block_id -> [workload, root hash, conversation, shared, own hash]
        # for every cached block, dropped when the block is evicted.
        self.meta: Dict[int, List[Any]] = {}
        # content hash -> prefix root, for cached blocks.
        self._root: Dict[int, int] = {}
        self.free_table: Dict[int, _WardEntry] = {}
        self._heaps: Dict[Any, List[Tuple[tuple, int, int]]] = {}
        self._versions = itertools.count()
        self._pushes = 0

    # --- block metadata ----------------------------------------------------
    def admit(self, block_id: int, content_hash: Optional[int] = None,
              parent_hash: Optional[int] = None,
              owner: Optional[str] = None) -> None:
        workload, conversation = request_tag(owner)
        if parent_hash is None:
            root = content_hash
            self.roots.observe(root)
        else:
            # If the parent was evicted, its hash stands in for the root.
            root = self._root.get(parent_hash, parent_hash)
        if content_hash is not None:
            self._root[content_hash] = root
            # Computed again after WARD evicted it: that eviction was a
            # mistake, count it as a reuse instead.
            self.model.on_recreate(content_hash, self._clock())
        self.meta[block_id] = [workload, root, conversation, False,
                               content_hash]

    def hit(self, block_id: int, owner: Optional[str] = None) -> None:
        meta = self.meta.get(block_id)
        if meta is None:
            return
        if meta[1] is not None and meta[1] == meta[4]:
            self.roots.observe(meta[1])  # one request starting with it
        _, conversation = request_tag(owner)
        if conversation is not None and conversation != meta[2]:
            meta[3] = True

    def block_class(self, block_id: int) -> Any:
        meta = self.meta.get(block_id)
        if self.cls_mode == "none":
            base = "all"
        elif meta is None:
            base = "?"
        elif self.cls_mode == "tag":
            base = meta[0] if meta[0] is not None else "?"
        else:
            base = self.roots.classify(meta[1])
        shared = bool(meta[3]) if meta is not None else False
        return (base, shared if self.split_shared else False)

    # --- evictor interface -------------------------------------------------
    def __contains__(self, block_id: int) -> bool:
        return block_id in self.free_table

    def _push(self, block_id: int, entry: _WardEntry) -> None:
        entry.version = next(self._versions)
        heapq.heappush(self._heaps.setdefault(entry.cls, []),
                       ((entry.idle_since, -entry.depth), entry.version,
                        block_id))
        self._pushes += 1
        if self._pushes > 4 * max(len(self.free_table), 1024):
            self._cleanup()

    def _cleanup(self) -> None:
        """Drop entries of reused or re-added blocks from the heaps."""
        self._pushes = 0
        for cls, heap in list(self._heaps.items()):
            live = [item for item in heap if self._is_current(item)]
            if live:
                heapq.heapify(live)
                self._heaps[cls] = live
                self._pushes += len(live)
            else:
                del self._heaps[cls]

    def _is_current(self, item: Tuple[tuple, int, int]) -> bool:
        entry = self.free_table.get(item[2])
        return entry is not None and entry.version == item[1]

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float):
        # A block that was never marked accessed has no time yet.
        idle_since = last_accessed if last_accessed > 0 else self._clock()
        entry = _WardEntry(content_hash, num_hashed_tokens, idle_since,
                           self.block_class(block_id))
        self.free_table[block_id] = entry
        self._push(block_id, entry)

    def update(self, block_id: int, last_accessed: float):
        entry = self.free_table[block_id]
        entry.idle_since = last_accessed
        self._push(block_id, entry)

    def remove(self, block_id: int):
        if block_id not in self.free_table:
            raise ValueError(
                "Attempting to remove block that's not in the evictor")
        entry = self.free_table.pop(block_id)
        # Reused: one observation of the class's reuse gap.
        self.model.on_reuse(entry.cls, self._clock() - entry.idle_since)

    def _head(self, cls: Any) -> Optional[Tuple[tuple, int, int]]:
        heap = self._heaps[cls]
        while heap:
            if self._is_current(heap[0]):
                return heap[0]
            heapq.heappop(heap)
        return None

    def evict(self) -> Tuple[int, int]:
        now = self._clock()
        heads = {}
        for cls in list(self._heaps):
            head = self._head(cls)
            if head is None:
                del self._heaps[cls]
            else:
                heads[cls] = head[0]
        if not heads:
            raise ValueError("No usable cache memory left")
        cls = _ward.pick_class(heads, self.model, now)
        _, _, block_id = heapq.heappop(self._heaps[cls])
        entry = self.free_table.pop(block_id)
        self.model.on_evict(cls, now - entry.idle_since, entry.content_hash,
                            entry.idle_since)
        self.meta.pop(block_id, None)
        self._root.pop(entry.content_hash, None)
        return block_id, entry.content_hash

    @property
    def num_blocks(self) -> int:
        return len(self.free_table)


def parse_policy(spec: str) -> Tuple[EvictionPolicy, Dict[str, str]]:
    """"LRU", "fifo", "WARD:cls=infer,share=0" -> (policy, options)."""
    name, options = _ward.parse_options(spec)
    try:
        policy = EvictionPolicy[name.upper()]
    except KeyError:
        raise ValueError(
            f"Unknown cache eviction policy {spec!r}; choose from "
            f"{[p.name for p in EvictionPolicy]}") from None
    if policy == EvictionPolicy.WARD:
        _ward.ward_options(options)  # raises on unknown options
    elif options:
        raise ValueError(f"Policy {policy.name} takes no options: {spec!r}")
    return policy, options


def make_evictor(eviction_policy: EvictionPolicy,
                 options: Optional[Dict[str, str]] = None) -> Evictor:
    if eviction_policy == EvictionPolicy.LRU:
        return LRUEvictor()
    if eviction_policy in (EvictionPolicy.FIFO, EvictionPolicy.LFU):
        return RankedEvictor(eviction_policy)
    if eviction_policy == EvictionPolicy.WARD:
        return WARDEvictor(options)
    raise ValueError(f"Unknown cache eviction policy: {eviction_policy}")
