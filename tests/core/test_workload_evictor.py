import json
import random

from vllm.core.evictor import LRUEvictor, WorkloadAwareEvictor
from vllm.utils import Device


def test_single_workload_equals_lru():
    rng = random.Random(0)
    lru, aware = LRUEvictor(), WorkloadAwareEvictor()
    free, used = set(), set(range(40))
    for step in range(500):
        op = rng.random()
        if op < 0.5 and used:
            block = rng.choice(sorted(used))
            used.remove(block)
            free.add(block)
            # Ties in last_accessed (several blocks per tick), varying depth.
            args = (block, rng.randrange(10**6), rng.randrange(1, 9) * 16,
                    float(step // 4))
            aware.tag(block, "chat")
            lru.add(*args)
            aware.add(*args)
        elif op < 0.75 and free:
            block = rng.choice(sorted(free))
            free.remove(block)
            used.add(block)
            lru.remove(block)
            aware.remove(block)
        elif free:
            evicted = lru.evict()[0]
            assert aware.evict()[0] == evicted
            free.remove(evicted)
            used.add(evicted)


def test_workload_aware_choice(tmp_path, monkeypatch):
    params = tmp_path / "params.json"
    params.write_text(json.dumps({
        "chat": {"reuse_prob": 0.8, "mean_reuse_s": 30.0},
        "agent": {"reuse_prob": 0.8, "mean_reuse_s": 1.0}}))
    monkeypatch.setenv("VLLM_PREFIX_WORKLOAD_PARAMS", str(params))
    evictor = WorkloadAwareEvictor()
    evictor._clock = lambda: 100.0
    evictor.tag(1, "chat")
    evictor.add(1, 11, 16, 80.0)  # idle 20 s: LRU would evict this one
    evictor.tag(2, "agent")
    evictor.add(2, 22, 16, 95.0)  # idle 5 s, but agents reuse within ~1 s
    assert evictor.evict() == (2, 22)


def test_scheduler_tags_blocks(monkeypatch):
    from tests.core.utils import create_dummy_prompt
    from vllm.config import CacheConfig, SchedulerConfig
    from vllm.core.scheduler import Scheduler

    monkeypatch.setenv("VLLM_PREFIX_EVICTION_POLICY", "WORKLOAD")
    cache = CacheConfig(4, 1.0, 0, "auto", enable_prefix_caching=True)
    cache.num_gpu_blocks, cache.num_cpu_blocks = 8, 8
    config = SchedulerConfig("generate", max_num_batched_tokens=16,
                             max_num_seqs=1, max_model_len=16)
    scheduler = Scheduler(config, cache, None)
    allocator = scheduler.block_manager.block_allocator._allocators[Device.GPU]
    # The helper needs a numeric id (it becomes the seq id); tag it after.
    _, group = create_dummy_prompt("1", prompt_length=8, block_size=4)
    group.request_id = "agent@1"
    scheduler.add_seq_group(group)
    scheduler.schedule()
    scheduler._preempt_by_recompute(scheduler.running.pop())
    evictor = allocator.evictor
    assert isinstance(evictor, WorkloadAwareEvictor) and evictor.num_blocks
    assert all(evictor.workload[block] == "agent"
               for block in evictor.free_table)


def test_finished_requests_tag_blocks(monkeypatch):
    # Most requests finish in the engine's output processor, not through the
    # scheduler, so check tagging end to end.
    from collections import Counter

    from vllm import EngineArgs, LLMEngine, SamplingParams, TokensPrompt

    monkeypatch.setenv("VLLM_PREFIX_EVICTION_POLICY", "WORKLOAD")
    engine = LLMEngine.from_engine_args(EngineArgs(
        model="facebook/opt-125m", enable_prefix_caching=True, block_size=16,
        max_model_len=512, simulator_kv_cache_memory_gb=0.0625))
    for request_id, start in (("cmpl-agent@1-0-0", 1000),
                              ("cmpl-coding@2-0-0", 2000)):
        engine.add_request(
            request_id,
            TokensPrompt(prompt_token_ids=list(range(start, start + 64))),
            SamplingParams(max_tokens=20, ignore_eos=True))
    while engine.has_unfinished_requests():
        engine.step()
    evictor = engine.scheduler[0].block_manager.block_allocator._allocators[
        Device.GPU].evictor
    assert Counter(evictor.queue_of.values()) == {"agent": 5, "coding": 5}
