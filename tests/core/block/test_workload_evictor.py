"""Milestone 3: tests for WorkloadEvictor (ONESHOT, FASTAGE, LECAR3, LECAR) and the
workload tag (set_cache_owner)."""
import pytest

from vllm.core.block.common import cache_owner_workload, set_cache_owner
from vllm.core.evictor import EvictionPolicy, WorkloadEvictor, make_evictor


def cache(evictor, block_id, workload, last, depth=16, content_hash=None):
    """Cache a block for `workload` and free it at time `last`."""
    set_cache_owner(f"cmpl-{workload}-{block_id}-0-0")
    content_hash = 1000 + block_id if content_hash is None else content_hash
    evictor.admit(block_id, content_hash)
    evictor.add(block_id, content_hash, depth, last)


def reuse(evictor, block_id, last, depth=16):
    """A new request reuses a free block, then frees it again at `last`."""
    content_hash = evictor.candidates[block_id][0]
    evictor.remove(block_id)
    evictor.hit(block_id)
    evictor.add(block_id, content_hash, depth, last)


# ---- workload tag ----------------------------------------------------------

@pytest.mark.parametrize("request_id, workload", [
    ("cmpl-chat-394-0-0", "chat"),       # engine ID for X-Request-Id chat-394-0
    ("cmpl-agent-12-3-0", "agent"),
    ("cmpl-api-5-0-0", "api"),
    ("api-5-0", "api"),                  # without vLLM's cmpl- prefix
])
def test_set_cache_owner_reads_workload_prefix(request_id, workload):
    set_cache_owner(request_id)
    assert cache_owner_workload() == workload


def test_make_evictor_builds_workload_evictor():
    for policy in (EvictionPolicy.ONESHOT, EvictionPolicy.FASTAGE,
                   EvictionPolicy.LECAR3, EvictionPolicy.LECAR):
        evictor = make_evictor(policy)
        assert isinstance(evictor, WorkloadEvictor)
        assert evictor.policy == policy


@pytest.mark.parametrize("policy", [EvictionPolicy.ONESHOT,
                                    EvictionPolicy.FASTAGE,
                                    EvictionPolicy.LECAR3,
                                    EvictionPolicy.LECAR])
def test_empty_evictor_raises(policy):
    with pytest.raises(ValueError):
        WorkloadEvictor(policy).evict()


# ---- ONESHOT ---------------------------------------------------------------

def test_oneshot_evicts_never_reused_api_block_first():
    evictor = WorkloadEvictor(EvictionPolicy.ONESHOT)
    cache(evictor, 1, "chat", last=1.0)    # oldest, but chat
    cache(evictor, 2, "api", last=5.0)     # newest, but API never reused
    cache(evictor, 3, "agent", last=2.0)
    assert evictor.evict()[0] == 2
    # Then plain LRU among the rest.
    assert evictor.evict()[0] == 1
    assert evictor.evict()[0] == 3
    assert evictor.num_blocks == 0


def test_oneshot_reused_api_block_is_ordinary_lru():
    evictor = WorkloadEvictor(EvictionPolicy.ONESHOT)
    cache(evictor, 1, "chat", last=1.0)
    cache(evictor, 2, "api", last=2.0)
    reuse(evictor, 2, last=3.0)            # API block with a hit: protected
    assert evictor.evict()[0] == 1
    assert evictor.evict()[0] == 2


def test_oneshot_ties_go_to_deepest_block():
    evictor = WorkloadEvictor(EvictionPolicy.ONESHOT)
    cache(evictor, 1, "api", last=1.0, depth=16)
    cache(evictor, 2, "api", last=1.0, depth=32)
    assert evictor.evict()[0] == 2


def test_evict_returns_hash_and_skips_removed_blocks():
    evictor = WorkloadEvictor(EvictionPolicy.ONESHOT)
    cache(evictor, 1, "api", last=1.0, content_hash=77)
    cache(evictor, 2, "api", last=2.0, content_hash=88)
    evictor.remove(1)                      # reused by a running request
    assert 1 not in evictor and 2 in evictor
    assert evictor.evict() == (2, 88)


# ---- FASTAGE ---------------------------------------------------------------

@pytest.mark.parametrize("api_idle, expected", [
    (1.0, 1),   # 32 x 1 s = 32 s < 50 s: the chat block is older, evict it
    (2.0, 2),   # 32 x 2 s = 64 s >= 50 s: the API block has aged out
])
def test_fastage_api_blocks_age_32x_faster(monkeypatch, api_idle, expected):
    monkeypatch.setattr("vllm.core.evictor.time.time", lambda: 100.0)
    evictor = WorkloadEvictor(EvictionPolicy.FASTAGE)
    cache(evictor, 1, "chat", last=100.0 - 50.0)
    cache(evictor, 2, "api", last=100.0 - api_idle)
    assert evictor.evict()[0] == expected


def test_fastage_falls_back_when_one_group_is_empty(monkeypatch):
    monkeypatch.setattr("vllm.core.evictor.time.time", lambda: 100.0)
    evictor = WorkloadEvictor(EvictionPolicy.FASTAGE)
    cache(evictor, 1, "chat", last=10.0)
    cache(evictor, 2, "chat", last=20.0)
    assert evictor.evict()[0] == 1
    evictor = WorkloadEvictor(EvictionPolicy.FASTAGE)
    cache(evictor, 3, "api", last=99.9)    # only fresh API blocks left
    assert evictor.evict()[0] == 3


# ---- LECAR3 ----------------------------------------------------------------

def force_expert(evictor, name):
    evictor.weights = {e: 1.0 if e == name else 0.0 for e in evictor.experts}


def test_lecar3_starts_with_equal_weights():
    evictor = WorkloadEvictor(EvictionPolicy.LECAR3)
    assert evictor.weights == pytest.approx(
        {"LRU": 1 / 3, "LFU": 1 / 3, "ONESHOT": 1 / 3})


@pytest.mark.parametrize("expert, expected", [
    ("LRU", 1),       # least recently used
    ("LFU", 2),       # fewest hits; ties go to the earliest admitted (2 before 3)
    ("ONESHOT", 3),   # API block never reused
])
def test_lecar3_follows_chosen_expert(expert, expected):
    evictor = WorkloadEvictor(EvictionPolicy.LECAR3)
    cache(evictor, 1, "chat", last=1.0)
    cache(evictor, 2, "chat", last=2.0)
    cache(evictor, 3, "api", last=3.0)
    reuse(evictor, 1, last=1.5)
    force_expert(evictor, expert)
    assert evictor.evict()[0] == expected


def test_lecar3_penalizes_expert_whose_eviction_comes_back():
    evictor = WorkloadEvictor(EvictionPolicy.LECAR3)
    cache(evictor, 1, "chat", last=1.0, content_hash=555)
    cache(evictor, 2, "chat", last=2.0)
    force_expert(evictor, "LRU")
    assert evictor.evict() == (1, 555)
    assert 555 in evictor.ghosts["LRU"]

    evictor.weights = {e: 1 / 3 for e in evictor.experts}
    set_cache_owner("cmpl-chat-9-0-0")
    evictor.admit(9, 555)                  # the evicted content is cached again
    assert 555 not in evictor.ghosts["LRU"]
    assert evictor.weights["LRU"] < 1 / 3
    assert evictor.weights["LFU"] == pytest.approx(evictor.weights["ONESHOT"])
    assert sum(evictor.weights.values()) == pytest.approx(1.0)


def test_lecar3_ghost_list_stays_about_cache_size():
    # A full cache of 4 blocks: every eviction makes room for a new block.
    evictor = WorkloadEvictor(EvictionPolicy.LECAR3)
    force_expert(evictor, "LRU")
    for block_id in range(4):
        cache(evictor, block_id, "chat", last=float(block_id))
    for block_id in range(4, 20):
        evictor.evict()
        cache(evictor, block_id, "chat", last=float(block_id))
        assert len(evictor.ghosts["LRU"]) <= 4


# ---- LECAR (plain LeCaR, no tag) ------------------------------------------

def test_lecar_has_two_experts():
    assert WorkloadEvictor(EvictionPolicy.LECAR).weights == pytest.approx(
        {"LRU": 0.5, "LFU": 0.5})


@pytest.mark.parametrize("expert", ["LRU", "LFU"])
def test_lecar_ignores_the_tag(expert):
    evictor = WorkloadEvictor(EvictionPolicy.LECAR)
    cache(evictor, 1, "chat", last=1.0)
    cache(evictor, 2, "api", last=5.0)     # ONESHOT would take this one first
    force_expert(evictor, expert)
    assert evictor.evict()[0] == 1         # oldest, and tied on hits -> earliest


def test_lecar_penalizes_expert_whose_eviction_comes_back():
    evictor = WorkloadEvictor(EvictionPolicy.LECAR)
    cache(evictor, 1, "chat", last=1.0, content_hash=555)
    cache(evictor, 2, "chat", last=2.0)
    force_expert(evictor, "LFU")
    assert evictor.evict() == (1, 555)
    evictor.weights = {"LRU": 0.5, "LFU": 0.5}
    set_cache_owner("cmpl-chat-9-0-0")
    evictor.admit(9, 555)
    assert evictor.weights["LFU"] < 0.5 < evictor.weights["LRU"]
    assert sum(evictor.weights.values()) == pytest.approx(1.0)


# ---- through the allocator and the scheduler -------------------------------

def test_scheduler_tags_blocks_with_request_workload(monkeypatch):
    """block_manager.allocate tags each new block with its request's workload,
    and the allocator passes it to WorkloadEvictor."""
    import time

    from vllm.config import CacheConfig, SchedulerConfig
    from vllm.core.scheduler import Scheduler
    from vllm.inputs import token_inputs
    from vllm.sampling_params import SamplingParams
    from vllm.sequence import Sequence, SequenceGroup
    from vllm.utils import Device

    monkeypatch.setenv("VLLM_PREFIX_EVICTION_POLICY", "ONESHOT")
    cache_config = CacheConfig(4, 1.0, 0, "auto", enable_prefix_caching=True)
    cache_config.num_gpu_blocks, cache_config.num_cpu_blocks = 8, 8
    config = SchedulerConfig("generate", max_num_batched_tokens=64,
                             max_num_seqs=2, max_model_len=16)
    scheduler = Scheduler(config, cache_config, None)
    allocator = scheduler.block_manager.block_allocator._allocators[Device.GPU]
    assert isinstance(allocator.evictor, WorkloadEvictor)

    tables = {}
    for seq_id, (request_id, first) in enumerate((("cmpl-api-1-0-0", 0),
                                                  ("cmpl-chat-2-0-0", 100))):
        seq = Sequence(seq_id, inputs=token_inputs(list(range(first, first + 8))),
                       block_size=4)
        scheduler.add_seq_group(SequenceGroup(
            request_id=request_id, seqs=[seq], arrival_time=time.time(),
            sampling_params=SamplingParams(max_tokens=4)))
        scheduler.schedule()
        tables[request_id] = scheduler.block_manager.get_block_table(seq)
    for request_id, workload in (("cmpl-api-1-0-0", "api"), ("cmpl-chat-2-0-0", "chat")):
        for block_id in tables[request_id]:
            assert allocator.evictor.meta[block_id][0] == workload


@pytest.mark.parametrize("policy", [EvictionPolicy.ONESHOT, EvictionPolicy.LECAR3])
def test_allocator_evicts_through_workload_evictor(policy):
    """Through PrefixCachingBlockAllocator: blocks are admitted with their
    content hash and workload, and ONESHOT evicts API blocks before chat ones
    even when the chat blocks were freed earlier."""
    from tests.core.block.test_prefix_caching_block import (
        TestPrefixCachingBlockAllocator)
    from vllm.core.block.prefix_caching_block import PrefixCachingBlockAllocator

    chain = TestPrefixCachingBlockAllocator.create_immutable_chain
    allocator = PrefixCachingBlockAllocator(num_blocks=4, block_size=4,
                                            eviction_policy=policy)
    set_cache_owner("cmpl-chat-1-0-0")
    chat = chain(4, list(range(8)), allocator)
    set_cache_owner("cmpl-api-2-0-0")
    api = chain(4, list(range(100, 108)), allocator)
    evictor = allocator.evictor
    assert [evictor.meta[b.block_id][0] for b in chat + api] == ["chat"] * 2 + ["api"] * 2
    chat_hashes = [b.content_hash for b in chat]
    api_ids, api_hashes = {b.block_id for b in api}, {b.content_hash for b in api}
    allocator.mark_blocks_as_computed([])
    for block in chat + api:              # chat freed first, so LRU would take it first
        allocator.free(block)

    if policy == EvictionPolicy.LECAR3:
        force_expert(evictor, "ONESHOT")
    set_cache_owner("cmpl-chat-3-0-0")
    new = chain(4, list(range(200, 208)), allocator)
    assert {b.block_id for b in new} == api_ids
    assert all(h in allocator._cached_blocks for h in chat_hashes)
    assert not any(h in allocator._cached_blocks for h in api_hashes)
    if policy == EvictionPolicy.LECAR3:
        # The ghost list remembers the evicted API blocks by content hash.
        assert set(evictor.ghosts["ONESHOT"]) == api_hashes
