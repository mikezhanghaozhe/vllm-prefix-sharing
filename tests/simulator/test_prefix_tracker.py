"""Tests for the M2 measurement layer (vllm/prefix_tracker.py) and the
eviction policies (vllm/core/sim_evictors.py).

Run with:  pytest tests/simulator/test_prefix_tracker.py -v

The first group is pure Python. The last group (`engine`) runs the real v0
engine in simulator mode like tests/simulator/test_simulator.py does and is the
one that checks the assumptions about vLLM's internals: that the tracker's
block hashes equal the allocator's content hashes and that the installed
evictors are really used.
"""
import json
import os

import pytest

from vllm.core import sim_evictors
from vllm.core.sim_evictors import FIFOEvictor, LFUEvictor, LRUEvictor
from vllm.prefix_tracker import PrefixCacheTracker

BS = 4


def fake_hash(is_first, prev, ids):
    return hash((is_first, prev, tuple(ids)))


class FakeSeq:

    def __init__(self, prompt, output=()):
        self.prompt, self.output = list(prompt), list(output)
        self.computed = 0  # num_computed_tokens

    def get_num_computed_tokens(self):
        return self.computed

    def get_len(self):
        return len(self.prompt) + len(self.output)

    def get_prompt_token_ids(self):
        return tuple(self.prompt)

    def get_token_ids(self):
        return self.prompt + self.output


def read_events(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


@pytest.fixture
def tracker(tmp_path):
    t = PrefixCacheTracker(BS, str(tmp_path / "s.jsonl"), hash_fn=fake_hash)
    yield t
    t.close()


# ------------------------------------------------------------- evictors


def fill(evictor, entries):
    # entries: (block_id, content_hash, num_hashed_tokens, last_accessed)
    for e in entries:
        evictor.add(*e)


def test_lru_order_and_tiebreak():
    ev = LRUEvictor()
    fill(ev, [(1, 11, 4, 5.0), (2, 22, 4, 1.0), (3, 33, 8, 1.0),
              (4, 44, 4, 3.0)])
    # oldest first; among equals the longer hashed prefix goes first
    assert [ev.evict()[0] for _ in range(4)] == [3, 2, 4, 1]
    with pytest.raises(ValueError):
        ev.evict()


def test_evictor_remove_and_readd_ignores_stale_heap_entries():
    ev = LRUEvictor()
    fill(ev, [(1, 11, 4, 1.0), (2, 22, 4, 2.0)])
    ev.remove(1)  # block 1 is reused by a request...
    assert 1 not in ev and ev.num_blocks == 1
    ev.add(1, 11, 4, 9.0)  # ...and freed again, now the most recent
    assert [ev.evict()[0] for _ in range(2)] == [2, 1]


def test_evictor_heap_stays_bounded():
    # Blocks that are reused and freed over and over leave stale heap
    # entries; the heap must be compacted instead of growing forever.
    ev = LRUEvictor()
    fill(ev, [(b, b, 4, 0.0) for b in range(10)])
    for t in range(1, 5000):
        b = t % 10
        ev.remove(b)
        ev.add(b, b, 4, float(t))
    assert len(ev._heap) <= ev.CLEANUP_THRESHOLD * 64 + 1
    # order is still LRU after compaction
    assert [ev.evict()[0] for _ in range(10)] == [
        t % 10 for t in range(4990, 5000)]


def test_fifo_ignores_recency(monkeypatch):
    ev = FIFOEvictor()
    fill(ev, [(1, 11, 4, 1.0), (2, 22, 4, 2.0), (3, 33, 4, 3.0)])
    ev.remove(1)
    ev.add(1, 11, 4, 99.0)  # touched most recently, but inserted first
    assert ev.evict()[0] == 1


def test_lfu_prefers_evicting_rarely_used_blocks():
    class T:
        live = {}

        def on_evict(self, h, now):
            pass

    class Life:

        def __init__(self, hits):
            self.hits = hits

    monkeypatch_tracker = T()
    monkeypatch_tracker.live = {11: Life(5), 22: Life(0), 33: Life(2)}
    old = sim_evictors._tracker
    sim_evictors._tracker = monkeypatch_tracker
    try:
        ev = LFUEvictor()
        fill(ev, [(1, 11, 4, 1.0), (2, 22, 4, 2.0), (3, 33, 4, 3.0)])
        assert [ev.evict()[0] for _ in range(3)] == [2, 3, 1]
    finally:
        sim_evictors._tracker = old


def test_evictor_reports_to_tracker(tracker):
    old = sim_evictors._tracker
    sim_evictors._tracker = tracker
    try:
        tracker.live[11] = type("L", (), {"lid": 0, "hits": 2})()
        ev = LRUEvictor()
        ev.add(1, 11, 4, 1.0)
        ev.evict()
        assert tracker.stats["evictions"] == 1
        assert 11 not in tracker.live
    finally:
        sim_evictors._tracker = old


def test_install_rejects_unknown_policy():
    with pytest.raises(ValueError):
        sim_evictors.install("mru")


# -------------------------------------------------------------- tracker


def test_shared_prefix_is_recorded_as_hits(tracker, tmp_path):
    shared = list(range(8))  # two full blocks
    a = FakeSeq(shared + [100, 101, 102, 103, 7])  # 3 full blocks + 1 token
    b = FakeSeq(shared + [200, 201, 202, 203, 7])
    tracker.on_prompt_step("a", {"conv_id": 1, "turn": 0}, {0: a}, 0, 10.0)
    tracker.on_prompt_step("b", {"conv_id": 2, "turn": 0}, {1: b}, 2, 12.5)
    tracker.close()
    ev = read_events(tmp_path / "s.jsonl")
    reqs = [e for e in ev if e["e"] == "r"]
    assert [r["cached"] for r in reqs] == [0, 8]
    assert [r["nb"] for r in reqs] == [3, 3]
    hits = [e for e in ev if e["e"] == "h"]
    assert len(hits) == 2 and all(h["s"] == 0 for h in hits)  # other conv
    assert all(abs(h["g"] - 2.5) < 1e-9 for h in hits)
    creates = [e for e in ev if e["e"] == "c"]
    assert len(creates) == 4  # 3 blocks of a + the tail block of b
    assert tracker.stats["untracked_hits"] == 0


def test_same_conversation_hits_are_flagged(tracker, tmp_path):
    p = list(range(8))
    tracker.on_prompt_step("a", {"conv_id": 5}, {0: FakeSeq(p + [1])}, 0, 1.0)
    tracker.on_prompt_step("b", {"conv_id": 5}, {1: FakeSeq(p + [1, 2])}, 2,
                           2.0)
    tracker.close()
    hits = [e for e in read_events(tmp_path / "s.jsonl") if e["e"] == "h"]
    assert hits and all(h["s"] == 1 for h in hits)


def _decode(tracker, rid, seq, tokens, now):
    """Mimic vLLM: a sampled token is appended to the sequence, and the next
    decode step (which writes it to the block table) calls on_decode_step."""
    for tok in tokens:
        seq.output.append(tok)
        tracker.on_decode_step(rid, 0, seq, now)


def test_decode_blocks_become_cacheable(tracker, tmp_path):
    # prompt of 5 tokens, then generate until a block boundary is crossed
    prompt = [1, 2, 3, 4, 5]
    seq = FakeSeq(prompt)
    tracker.on_prompt_step("a", {"conv_id": 1}, {0: seq}, 0, 1.0)
    _decode(tracker, "a", seq, [6, 7, 8, 9], 2.0)  # 8 -> block 1 is full
    # turn 2: its prompt is prompt+response (+ more), so block 1 must be a hit
    nxt = FakeSeq(prompt + [6, 7, 8, 9, 10])
    tracker.on_prompt_step("b", {"conv_id": 1}, {1: nxt}, 2, 3.0)
    tracker.close()
    ev = read_events(tmp_path / "s.jsonl")
    assert tracker.stats["untracked_hits"] == 0
    assert [e["i"] for e in ev if e["e"] == "h"] == [0, 1]


def test_final_token_block_is_not_cached(tracker):
    # vLLM never writes a request's last sampled token to the block table, so
    # a block completed by that token is not cached. Here token 8 is the last
    # one: no decode step runs after it.
    seq = FakeSeq([1, 2, 3, 4, 5])
    tracker.on_prompt_step("a", {}, {0: seq}, 0, 1.0)
    _decode(tracker, "a", seq, [6, 7], 2.0)
    seq.output.append(8)  # sampled, request finishes
    assert len(tracker.live) == 1  # only the prompt's full block


def test_recompute_after_preemption_is_tracked(tracker, tmp_path):
    seq = FakeSeq([1, 2, 3, 4, 5])
    tracker.on_prompt_step("a", {"conv_id": 1}, {0: seq}, 0, 1.0)
    _decode(tracker, "a", seq, [6, 7, 8], 2.0)
    # Preempted: its blocks are evicted, then it is prefilled again from
    # scratch over prompt + generated tokens (2 full blocks, none cached).
    for h in list(tracker.live):
        tracker.on_evict(h, 3.0)
    seq.computed = 0
    tracker.on_prompt_step("a", {"conv_id": 1}, {0: seq}, 0, 4.0)
    assert len(tracker.live) == 2 and tracker.stats["recomputes"] == 1
    assert tracker.stats["requests"] == 1  # still one "r" record
    # a later chunk of the same prefill is ignored
    seq.computed = 4
    tracker.on_prompt_step("a", {"conv_id": 1}, {0: seq}, 0, 4.5)
    assert tracker.stats["recomputes"] == 1
    # the next turn hits both re-created blocks: no untracked hits
    nxt = FakeSeq([1, 2, 3, 4, 5, 6, 7, 8, 9])
    tracker.on_prompt_step("b", {"conv_id": 1}, {1: nxt}, 2, 5.0)
    assert tracker.stats["untracked_hits"] == 0
    tracker.close()
    assert sum(e["e"] == "r" for e in read_events(tmp_path / "s.jsonl")) == 2


def test_eviction_ends_a_lifetime(tracker, tmp_path):
    seq = FakeSeq(list(range(8)) + [0])
    tracker.on_prompt_step("a", {}, {0: seq}, 0, 1.0)
    h0 = next(iter(tracker.live))
    tracker.on_evict(h0, 5.0)
    tracker.on_evict(12345, 6.0)  # unknown hash -> counted, not fatal
    tracker.close()
    ev = read_events(tmp_path / "s.jsonl")
    assert any(e["e"] == "e" for e in ev)
    assert tracker.stats["evict_unknown"] == 1
    assert ev[-1]["e"] == "end"


def test_untracked_hit_is_counted(tracker):
    seq = FakeSeq(list(range(9)))
    tracker.on_prompt_step("x", {}, {0: seq}, 2, 1.0)  # claims 2 hit blocks
    assert tracker.stats["untracked_hits"] == 2


def test_no_block_tracking_without_prefix_caching(tmp_path):
    t = PrefixCacheTracker(BS, str(tmp_path / "s.jsonl"), track_blocks=False)
    t.on_prompt_step("a", {"conv_id": 1}, {0: FakeSeq(list(range(9)))}, 0, 1.0)
    t.close()
    kinds = {e["e"] for e in read_events(tmp_path / "s.jsonl")}
    assert kinds == {"meta", "r", "end"}


# --------------------------------------------------------------- engine
# These need the pinned vLLM checkout (and a model config / tokenizer from the
# Hugging Face hub), like the tests in test_simulator.py.

MODEL = "facebook/opt-125m"


def _engine(trace, stats, **kwargs):
    from vllm import EngineArgs, LLMEngine
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    return LLMEngine.from_engine_args(
        EngineArgs(model=MODEL, simulator=True, simulator_trace=trace,
                   enable_prefix_caching=True, simulator_stats_path=stats,
                   **kwargs))


def _run(engine, prompts, max_tokens=64):
    from vllm import SamplingParams
    for i, p in enumerate(prompts):
        engine.add_request(f"r{i}", p, SamplingParams(max_tokens=max_tokens))
        while engine.has_unfinished_requests():  # sequential: forces reuse
            engine.step()


@pytest.mark.engine
@pytest.mark.parametrize("policy", ["lru", "lfu", "fifo", "ward"])
def test_engine_tracker_hashes_match_allocator(tmp_path, policy):
    shared = "You are a helpful assistant. " * 20
    entries = [{"prompt": shared + f"Question {i}?", "response": f" Answer {i}.",
                "conv_id": i, "turn": 0} for i in range(3)]
    trace = tmp_path / "t.jsonl"
    trace.write_text("".join(json.dumps(e) + "\n" for e in entries))
    stats = str(tmp_path / "stats.jsonl")
    engine = _engine(str(trace), stats, simulator_eviction_policy=policy)
    _run(engine, [e["prompt"] for e in entries])
    tracker = engine.model_executor.tracker
    tracker.flush()
    ev = read_events(stats)
    reqs = [e for e in ev if e["e"] == "r"]
    assert [r["conv"] for r in reqs] == [0, 1, 2]
    assert reqs[0]["cached"] == 0 and reqs[1]["cached"] > 0
    # If the tracker's hashes differed from vLLM's, the allocator's hits would
    # show up as "untracked".
    assert tracker.stats["untracked_hits"] == 0
    assert tracker.stats["hits"] > 0


@pytest.mark.engine
@pytest.mark.parametrize("policy", ["lru", "lfu", "fifo", "ward"])
def test_engine_evictions_use_the_installed_policy(tmp_path, policy):
    entries = [{"prompt": f"Distinct prompt number {i} " * 6,
                "response": " ok " * 10, "conv_id": i, "turn": 0}
               for i in range(12)]
    trace = tmp_path / "t.jsonl"
    trace.write_text("".join(json.dumps(e) + "\n" for e in entries))
    stats = str(tmp_path / "stats.jsonl")
    engine = _engine(str(trace), stats, simulator_eviction_policy=policy,
                     num_gpu_blocks_override=16)
    _run(engine, [e["prompt"] for e in entries])
    tracker = engine.model_executor.tracker
    assert tracker.stats["evictions"] > 0
    assert tracker.stats["evict_unknown"] == 0
    from vllm.utils import Device
    gpu = engine.scheduler[0].block_manager.block_allocator._allocators[
        Device.GPU]
    assert type(gpu.evictor).name == policy


@pytest.mark.engine
@pytest.mark.parametrize("policy", ["lru", "lfu", "fifo", "ward"])
def test_engine_tracker_matches_allocator_under_preemption(tmp_path, policy):
    """Multi-turn conversations, all turns of a round sent at once, into a
    cache so small that vLLM preempts requests. Afterwards the blocks the
    tracker thinks are cached must be exactly the allocator's cached blocks:
    recomputed blocks must be tracked, and a block completed by a request's
    final token must not be (vLLM never caches it)."""
    import random
    from vllm import SamplingParams, TokensPrompt
    from vllm.utils import Device
    rng = random.Random(0)
    system = [rng.randrange(100, 30000) for _ in range(40)]
    entries = []
    for c in range(6):
        ctx = [2] + system
        for t in range(4):
            ctx = ctx + [rng.randrange(100, 30000)
                         for _ in range(rng.randrange(5, 60))]
            resp = [rng.randrange(100, 30000)
                    for _ in range(rng.randrange(5, 70))]
            entries.append({"conv_id": c, "turn": t,
                            "prompt_token_ids": list(ctx),
                            "response_token_ids": resp})
            ctx = ctx + resp + [2]  # opt-125m's EOS
    trace = tmp_path / "t.jsonl"
    trace.write_text("".join(json.dumps(e) + "\n" for e in entries))
    stats = str(tmp_path / "stats.jsonl")
    engine = _engine(str(trace), stats, simulator_eviction_policy=policy,
                     num_gpu_blocks_override=40)
    for t in range(4):
        for e in entries:
            if e["turn"] == t:
                engine.add_request(
                    f"{e['conv_id']}-{t}",
                    TokensPrompt(prompt_token_ids=e["prompt_token_ids"]),
                    SamplingParams(max_tokens=len(e["response_token_ids"]) +
                                   4))
        while engine.has_unfinished_requests():
            engine.step()
    tracker = engine.model_executor.tracker
    gpu = engine.scheduler[0].block_manager.block_allocator._allocators[
        Device.GPU]
    assert tracker.stats["recomputes"] > 0  # the scenario did preempt
    assert tracker.stats["evict_unknown"] == 0
    assert set(tracker.live) == set(gpu._cached_blocks)


def test_cached_prefix_lookup_stops_at_first_evicted_block():
    """FIFO / LFU can evict an early block of a sequence and keep later ones.
    vLLM's lookup used a binary search that then reported the evicted block
    (and everything after it) as cached. It must stop at the first hole."""
    from vllm.core.block.prefix_caching_block import (
        PrefixCachingBlockAllocator)
    bs = 4
    alloc = PrefixCachingBlockAllocator(num_blocks=8, block_size=bs)
    prev, blocks = None, []
    for i in range(4):
        prev = alloc.allocate_immutable_block(
            prev_block=prev, token_ids=list(range(i * bs, (i + 1) * bs)))
        blocks.append(prev)
    alloc.mark_blocks_as_computed([])
    hashes = [b.content_hash for b in blocks]
    assert alloc.find_cached_blocks_prefix(hashes) == hashes
    # Evict block 1 only: blocks 2 and 3 stay cached.
    alloc._cached_blocks.pop(hashes[1])
    assert alloc.find_cached_blocks_prefix(hashes) == hashes[:1]
