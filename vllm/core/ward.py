"""WARD: Workload-Aware Reuse-Density eviction for prefix caches (M3 Task 2).

This module holds the policy's *model*: what it learns and how it scores a
block. It has no vLLM dependency so the engine evictor
(vllm/core/sim_evictors.py) and the offline cache simulator
(experiments/offline_cache_sim.py) share exactly the same logic.

Idea
----
A free (reference count 0) block in the prefix cache is worth keeping if it
is likely to be reused *soon*. How likely and how soon depends on the
workload: a chatbot block waits for a human (seconds to minutes, and never
again once the conversation ends), an agent block waits for a tool call
(about a second), an API's system prompt is reused by unrelated requests all
the time. LRU treats an idle age of 5 s the same everywhere, although for an
agent it means "the trajectory is over" and for a chat "the user is still
typing". WARD learns these patterns online, per workload class, and evicts
the block with the lowest expected reuse density:

    density(class, age) = E[# reuses before the block leaves the cache]
                          / E[remaining time the block occupies the cache]

estimated from the class's history of idle ages: when a free block of the
class was reused (`on_reuse`, age at reuse) and when one was evicted without
being reused (`on_evict`). This is the hit-density idea of LHD (Beckmann et
al., NSDI'18) adapted to prefix caching:

  * classes: the workload tag sent by the client, or a class inferred from
    the request's first block (its system prompt / template, see
    RootClasses), so no client cooperation is needed; each class is further
    split into blocks hit by more than one conversation ("shared",
    typically system prompts) and private ones;
  * per-class LRU order: within a class, blocks are kept in LRU order (ties:
    deepest block of a prefix chain first, as in vLLM, so a chain is never
    cut in the middle). On eviction only the LRU head of each class is
    scored and the head with the lowest density goes. With one class WARD
    is exactly LRU; the learned densities only decide *between* classes;
  * ghost correction: an evicted block cannot show that it would have been
    reused, so a policy that evicts a class early would learn that the
    class is never reused and evict it even earlier. WARD remembers
    recently evicted blocks; when one is computed again, the eviction is
    rewritten as a reuse at its true idle age.

All counts decay exponentially so the model follows workload shifts.
"""
import math
from collections import OrderedDict
from typing import Dict, Hashable, Optional, Tuple

# Idle-age buckets (seconds): [0, 1/8), [1/8, 1/4), [1/4, 1/2), ... doubling;
# the last bucket is open ended.
_BASE = 0.125
NUM_BUCKETS = 20
_LOWER = [0.0] + [_BASE * 2.0**(i - 1) for i in range(1, NUM_BUCKETS)]
_UPPER = _LOWER[1:] + [_LOWER[-1] * 2.0]
_MID = [(lo + hi) / 2.0 for lo, hi in zip(_LOWER, _UPPER)]


def bucket(age: float) -> int:
    if age < _BASE:
        return 0
    return min(NUM_BUCKETS - 1, int(math.log2(age / _BASE)) + 1)


class _Hist:
    __slots__ = ("hit", "evict")

    def __init__(self) -> None:
        self.hit = [0.0] * NUM_BUCKETS
        self.evict = [0.0] * NUM_BUCKETS

    def total(self) -> float:
        return sum(self.hit) + sum(self.evict)

    def scale(self, f: float) -> None:
        self.hit = [x * f for x in self.hit]
        self.evict = [x * f for x in self.evict]


class WardModel:
    """Per-class reuse statistics and the reuse-density score.

    prior: pseudo-observations borrowed from the pooled (all-class)
        histogram, so a class seen only a few times behaves like the average.
    decay_every: halve all counts after this many observations.
    max_ghosts: how many evicted blocks are remembered for ghost correction
        (0 disables it).
    """

    def __init__(self,
                 prior: float = 8.0,
                 decay_every: int = 500_000,
                 max_ghosts: int = 200_000) -> None:
        self.prior = prior
        self.decay_every = decay_every
        self.max_ghosts = max_ghosts
        self.classes: Dict[Hashable, _Hist] = {}
        self.pooled = _Hist()
        self._since_decay = 0
        # key -> (class, idle start time, bucket counted as an eviction)
        self._ghosts: "OrderedDict[Hashable, Tuple[Hashable, float, int]]" = (
            OrderedDict())
        self.stats = dict(reuses=0, evictions=0, ghost_hits=0)
        # (class, bucket) -> (hits, A, B) with occupancy = A - B * age; valid
        # until the next update (all heads of one eviction share it).
        self._memo: Dict[Tuple[Hashable, int], Tuple[float, float, float]] = {}

    # ----------------------------------------------------------- learning

    def _hist(self, cls: Hashable) -> _Hist:
        h = self.classes.get(cls)
        if h is None:
            h = self.classes[cls] = _Hist()
        return h

    def _tick(self) -> None:
        self._memo.clear()
        self._since_decay += 1
        if self.decay_every and self._since_decay >= self.decay_every:
            self._since_decay = 0
            for h in self.classes.values():
                h.scale(0.5)
            self.pooled.scale(0.5)

    def on_reuse(self, cls: Hashable, age: float) -> None:
        """A free block of `cls` was reused after being idle for `age` s."""
        k = bucket(max(age, 0.0))
        self._hist(cls).hit[k] += 1
        self.pooled.hit[k] += 1
        self.stats["reuses"] += 1
        self._tick()

    def on_evict(self, cls: Hashable, age: float, key: Hashable,
                 idle_since: float) -> None:
        """A free block of `cls` was evicted after being idle for `age` s.
        `key` (the content hash) and `idle_since` let a later recomputation
        of the same block turn this into a reuse (ghost correction)."""
        k = bucket(max(age, 0.0))
        self._hist(cls).evict[k] += 1
        self.pooled.evict[k] += 1
        self.stats["evictions"] += 1
        if self.max_ghosts:
            self._ghosts[key] = (cls, idle_since, k)
            self._ghosts.move_to_end(key)
            while len(self._ghosts) > self.max_ghosts:
                self._ghosts.popitem(last=False)
        self._tick()

    def on_recreate(self, key: Hashable, now: float) -> bool:
        """A block with content `key` is being computed again. If WARD had
        evicted it, that eviction was a mistake: it would have been reused
        after being idle for (now - idle_since) seconds."""
        g = self._ghosts.pop(key, None)
        if g is None:
            return False
        cls, idle_since, k = g
        h = self._hist(cls)
        h.evict[k] = max(0.0, h.evict[k] - 1)
        self.pooled.evict[k] = max(0.0, self.pooled.evict[k] - 1)
        kk = bucket(max(now - idle_since, 0.0))
        h.hit[kk] += 1
        self.pooled.hit[kk] += 1
        self.stats["ghost_hits"] += 1
        self._memo.clear()
        return True

    # ------------------------------------------------------------ scoring

    def density(self, cls: Hashable, age: float) -> float:
        """Expected reuses per second of cache occupancy for a free block
        of `cls` that has been idle for `age` seconds."""
        age = max(age, 0.0)
        k = bucket(age)
        key = (cls, k)
        m = self._memo.get(key)
        if m is None:
            h = self.classes.get(cls)
            p = self.pooled
            ptot = p.total()
            w = self.prior / ptot if ptot > 0 else 0.0
            hits = a = b = 0.0
            for j in range(k, NUM_BUCKETS):
                hj = p.hit[j] * w
                ej = p.evict[j] * w
                if h is not None:
                    hj += h.hit[j]
                    ej += h.evict[j]
                n = hj + ej
                if n == 0.0:
                    continue
                hits += hj
                # expected time until an event in bucket j happens:
                # (upper_k - age) / 2 in the current bucket, mid_j - age later
                if j == k:
                    a += n * _UPPER[j] / 2.0
                    b += n / 2.0
                else:
                    a += n * _MID[j]
                    b += n
            m = self._memo[key] = (hits, a, b)
        hits, a, b = m
        if hits == 0.0:
            return 0.0
        return hits / max(a - b * age, 1e-3 * b)

    def reuse_probability(self, cls: Hashable, age: float) -> float:
        """P(reused before eviction | idle for `age`), for reporting."""
        k = bucket(max(age, 0.0))
        h = self.classes.get(cls)
        if h is None:
            return 0.0
        hit = sum(h.hit[k:])
        ev = sum(h.evict[k:])
        return hit / (hit + ev) if hit + ev > 0 else 0.0

    def snapshot(self) -> Dict[str, dict]:
        """Learned histograms, for analysis and plots."""
        return {str(c): {"hit": list(h.hit), "evict": list(h.evict)}
                for c, h in self.classes.items()}


class RootClasses:
    """Workload inference without tags: a request's first block is its
    system prompt / chat template, so requests of one application start
    with the same block. The `top` most frequent first blocks are classes of
    their own; everything else shares one "other" class. The ranking is
    refreshed every `refresh` requests."""

    def __init__(self, top: int = 16, refresh: int = 256) -> None:
        self.top = top
        self.refresh = refresh
        self.counts: Dict[Hashable, int] = {}
        self._classes: set = set()
        self._since = 0

    def observe(self, root: Hashable) -> None:
        self.counts[root] = self.counts.get(root, 0) + 1
        self._since += 1
        if self._since >= self.refresh or len(self.counts) <= self.top:
            self._since = 0
            ranked = sorted(self.counts, key=self.counts.get, reverse=True)
            self._classes = set(ranked[:self.top])

    def classify(self, root: Optional[Hashable]) -> Hashable:
        return root if root in self._classes else "other"


def parse_options(spec: str) -> Tuple[str, Dict[str, str]]:
    """'ward:cls=infer,share=0' -> ('ward', {'cls': 'infer', 'share': '0'})"""
    name, _, rest = spec.partition(":")
    opts: Dict[str, str] = {}
    for part in filter(None, rest.split(",")):
        k, _, v = part.partition("=")
        opts[k.strip()] = v.strip()
    return name.strip().lower(), opts


WARD_DEFAULTS = {
    "cls": "tag",  # tag | infer | none
    "share": "1",  # split classes into shared / private blocks
    "ghost": "1",  # ghost correction
}


def ward_options(opts: Optional[Dict[str, str]]) -> Dict[str, str]:
    out = dict(WARD_DEFAULTS)
    for k, v in (opts or {}).items():
        if k not in WARD_DEFAULTS:
            raise ValueError(f"unknown WARD option {k!r}; choose from "
                             f"{sorted(WARD_DEFAULTS)}")
        out[k] = v
    if out["cls"] not in ("tag", "infer", "none"):
        raise ValueError("WARD option cls must be tag, infer or none")
    for k in ("share", "ghost"):
        if out[k] not in ("0", "1"):
            raise ValueError(f"WARD option {k} must be 0 or 1")
    return out


def pick_class(heads: Dict[Hashable, Tuple[float, float, int]],
               model: WardModel, now: float) -> Hashable:
    """heads: class -> (idle_since, -depth, ...) of the class's LRU head.
    Returns the class whose head has the lowest density (ties: the head
    that has been idle longest)."""
    best, best_key = None, None
    for cls, head in heads.items():
        key = (model.density(cls, now - head[0]), head[0], head[1])
        if best_key is None or key < best_key:
            best, best_key = cls, key
    return best
