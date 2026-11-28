"""Tests for Milestone 3: the WARD policy and its evictor, the heap-based
FIFO/LFU evictor, request tagging, the simulated step time, the trace
conversion and replay timing, the offline cache simulator, the workload
builders, and one end-to-end engine run.

Run with:  VLLM_FORCE_SIMULATOR=1 VLLM_USE_V1=0 pytest tests/simulator/test_m3.py
"""
import asyncio
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "milestone3"))

import build_agentbank_trace as bab  # noqa: E402
import build_bailian_trace as bbt  # noqa: E402
import build_ccbench_trace as bcc  # noqa: E402
import build_mixed_workload as bmw  # noqa: E402
import offline  # noqa: E402
import prepare  # noqa: E402
import workload_common as wc  # noqa: E402

from vllm.config import SimulatorConfig  # noqa: E402
from vllm.core import ward  # noqa: E402
from vllm.core.block.common import request_tag  # noqa: E402
from vllm.core.evictor import (EvictionPolicy, RankedEvictor,  # noqa: E402
                               WARDEvictor, parse_policy)
from vllm.executor.simulator_executor import step_latency  # noqa: E402

# ------------------------------------------------------------- WARD model


def test_bucket_edges():
    assert ward.bucket(0.0) == 0 and ward.bucket(0.1) == 0
    assert ward.bucket(0.125) == 1 and ward.bucket(0.26) == 2
    assert ward.bucket(1e9) == ward.NUM_BUCKETS - 1
    assert all(ward.bucket(a) <= ward.bucket(b)
               for a, b in zip([0.2, 1, 7, 90], [0.3, 2, 9, 200]))


def test_density_prefers_class_reused_soon():
    m = ward.WardModel(prior=0)
    for _ in range(50):
        m.on_reuse("agent", 0.5)
        m.on_reuse("chat", 20.0)
    assert m.density("agent", 0.1) > m.density("chat", 0.1)
    # An agent block idle for 5 s is past every observed agent reuse.
    assert m.density("agent", 5.0) < m.density("chat", 5.0)


def test_density_drops_when_blocks_are_evicted_unused():
    m = ward.WardModel(prior=0, max_ghosts=0)
    for _ in range(20):
        m.on_reuse("a", 1.0)
        m.on_reuse("b", 1.0)
    for i in range(60):
        m.on_evict("b", 1.0, i, 0.0)
    assert m.density("a", 0.5) > m.density("b", 0.5)
    assert m.reuse_probability("b", 0.5) == pytest.approx(0.25)


def test_ghost_correction_turns_an_eviction_into_a_reuse():
    m = ward.WardModel(prior=0)
    m.on_evict("c", 2.0, key=42, idle_since=10.0)
    assert m.on_recreate(42, now=40.0)
    h = m.classes["c"]
    assert sum(h.evict) == 0 and h.hit[ward.bucket(30.0)] == 1
    assert not m.on_recreate(42, now=50.0)  # only once
    assert m.stats["ghost_hits"] == 1


def test_root_classes_keep_the_most_frequent_first_blocks():
    rc = ward.RootClasses(top=2, refresh=1)
    for r in [1] * 5 + [2] * 3 + [3]:
        rc.observe(r)
    assert rc.classify(1) == 1 and rc.classify(2) == 2
    assert rc.classify(3) == "other" and rc.classify(None) == "other"


def test_policy_specs():
    assert parse_policy("WARD:cls=infer,share=0") == (
        EvictionPolicy.WARD, {"cls": "infer", "share": "0"})
    assert parse_policy("lru") == (EvictionPolicy.LRU, {})
    for bad in ["mru", "LRU:x=1", "WARD:k=3", "WARD:cls=maybe"]:
        with pytest.raises(ValueError):
            parse_policy(bad)


def test_request_tag():
    assert request_tag("cmpl-agent.12.3-0") == ("agent", "agent.12")
    assert request_tag("cmpl-bailian_api.7.0-0") == ("bailian_api",
                                                     "bailian_api.7")
    assert request_tag("cmpl-m2-394-1-0") == (None, "m2-394")
    assert request_tag(None) == (None, None)


# ----------------------------------------------------------- evictors


def test_ward_with_one_class_is_lru_with_deepest_first_ties():
    ev = WARDEvictor({"cls": "none", "share": "0"}, clock=lambda: 100.0)
    for block_id in range(1, 5):
        ev.admit(block_id, 10 + block_id, None, "cmpl-chat.1.0-0")
    ev.add(1, 11, 16, 5.0)
    ev.add(2, 12, 32, 3.0)
    ev.add(3, 13, 48, 3.0)
    ev.add(4, 14, 16, 9.0)
    assert [ev.evict()[0] for _ in range(4)] == [3, 2, 1, 4]
    with pytest.raises(ValueError):
        ev.evict()


def test_ward_evicts_the_class_least_likely_to_be_reused():
    """LRU would evict the chat block (idle longer); WARD has learned that
    agent blocks are reused within 0.5 s or never, and chat blocks after
    about 20 s, so the idle agent block goes first."""
    ev = WARDEvictor({"share": "0"}, model=ward.WardModel(prior=0),
                     clock=lambda: 10.0)
    ev.admit(1, 11, None, "cmpl-agent.1.0-0")
    ev.admit(2, 12, None, "cmpl-chat.2.0-0")
    for _ in range(50):
        ev.model.on_reuse(("agent", False), 0.5)
        ev.model.on_reuse(("chat", False), 20.0)
    ev.add(1, 11, 16, 8.0)  # agent block, idle 2 s
    ev.add(2, 12, 16, 5.0)  # chat block, idle 5 s
    assert ev.evict() == (1, 11)


def test_ward_tracks_sharing_reuse_and_ghosts():
    now = [50.0]
    ev = WARDEvictor(clock=lambda: now[0])
    ev.admit(1, 11, None, "cmpl-chat.1.0-0")
    ev.admit(2, 12, 11, "cmpl-chat.1.0-0")
    assert ev.meta[2][1] == 11  # root of the chain
    ev.hit(1, "cmpl-chat.1.1-0")  # same conversation, next turn
    assert ev.block_class(1) == ("chat", False)
    ev.hit(1, "cmpl-chat.7.0-0")  # another conversation
    assert ev.block_class(1) == ("chat", True)
    ev.add(1, 11, 16, 40.0)
    ev.remove(1)  # reused after 10 s
    assert ev.model.stats["reuses"] == 1
    ev.add(1, 11, 16, 45.0)
    assert ev.evict() == (1, 11)
    assert 1 not in ev.meta
    now[0] = 60.0
    ev.admit(5, 11, None, "cmpl-chat.9.0-0")  # computed again
    assert ev.model.stats["ghost_hits"] == 1


def test_ranked_evictor_fifo_and_lfu_order():
    fifo = RankedEvictor(EvictionPolicy.FIFO)
    for block_id in (1, 2, 3):
        fifo.admit(block_id)
    for block_id in (3, 1, 2):
        fifo.add(block_id, 10 + block_id, 16, 0.0)
    fifo.remove(2)
    fifo.add(2, 12, 16, 0.0)  # re-added: its old heap entry is stale
    assert [fifo.evict()[0] for _ in range(3)] == [1, 2, 3]
    with pytest.raises(ValueError):
        fifo.evict()

    lfu = RankedEvictor(EvictionPolicy.LFU)
    for block_id in (1, 2, 3, 4, 5):
        lfu.admit(block_id)
    lfu.hit(2)
    lfu.hit(2)
    lfu.hit(3)
    for block_id, depth in [(1, 16), (2, 16), (3, 16), (4, 16), (5, 32)]:
        lfu.add(block_id, 10 + block_id, depth, 0.0)
    # 0 hits: deepest first (5), then admission order (1, 4); then 3, 2.
    assert [lfu.evict()[0] for _ in range(5)] == [5, 1, 4, 3, 2]


def _group(request_id, seq_id, tokens):
    from vllm import SamplingParams
    from vllm.inputs import token_inputs
    from vllm.sequence import Sequence, SequenceGroup
    seq = Sequence(seq_id, inputs=token_inputs(tokens), block_size=4)
    return seq, SequenceGroup(request_id=request_id, seqs=[seq],
                              arrival_time=time.time(),
                              sampling_params=SamplingParams(max_tokens=4))


def test_ward_in_the_scheduler_tags_blocks_by_request(monkeypatch):
    from vllm.config import CacheConfig, SchedulerConfig
    from vllm.core.scheduler import Scheduler
    from vllm.utils import Device

    monkeypatch.setenv("VLLM_PREFIX_EVICTION_POLICY", "WARD")
    cache = CacheConfig(4, 1.0, 0, "auto", enable_prefix_caching=True)
    cache.num_gpu_blocks, cache.num_cpu_blocks = 4, 4
    config = SchedulerConfig("generate", max_num_batched_tokens=16,
                             max_num_seqs=1, max_model_len=16)
    scheduler = Scheduler(config, cache, None)
    allocator = scheduler.block_manager.block_allocator._allocators[Device.GPU]
    evictor = allocator.evictor
    assert isinstance(evictor, WARDEvictor)

    seq, group = _group("cmpl-agent.1.0-0", 1, list(range(8)))
    scheduler.add_seq_group(group)
    scheduler.schedule()
    first, second = scheduler.block_manager.get_block_table(seq)
    assert evictor.meta[first][:3] == ["agent", evictor.meta[first][4],
                                       "agent.1"]
    assert evictor.meta[second][1] == evictor.meta[first][4]  # same root
    scheduler.abort_seq_group("cmpl-agent.1.0-0")

    # Another conversation reuses both blocks: they become shared.
    _, group = _group("cmpl-agent.2.0-0", 2, list(range(8)))
    scheduler.add_seq_group(group)
    scheduler.schedule()
    assert evictor.block_class(first) == ("agent", True)
    scheduler.abort_seq_group("cmpl-agent.2.0-0")

    # A 4-block prompt needs the 2 cached blocks: WARD evicts them.
    _, group = _group("cmpl-chat.3.0-0", 3, list(range(100, 116)))
    scheduler.add_seq_group(group)
    scheduler.schedule()
    assert evictor.model.stats["evictions"] == 2


# ----------------------------------------------------------- step time


def test_step_latency_charges_only_uncached_prompt_tokens():
    config = SimulatorConfig(step_time=0.01, prefill_time_per_token=0.001,
                             decode_time_per_seq=0.002)
    prompt = SimpleNamespace(
        is_prompt=True, token_chunk_size=40, computed_block_nums=[0, 1],
        seq_data={1: SimpleNamespace(get_num_computed_tokens=lambda: 0)})
    decode = SimpleNamespace(is_prompt=False, seq_data={2: None, 3: None})
    req = SimpleNamespace(seq_group_metadata_list=[prompt, decode])
    # 40 prompt tokens, 32 of them cached; 2 decoding sequences.
    assert step_latency(req, config, 16) == pytest.approx(0.01 + 0.008 + 0.004)
    assert step_latency(req, SimulatorConfig(), 16) == 0.0


# ------------------------------------------------- trace conversion & replay


def _row(conv, turn, n, **timing):
    prompt = [1000 + conv] * (n + 10 * turn)
    return dict(conv_id=conv, turn=turn, prompt_token_ids=prompt,
                response_token_ids=[7] * 5, **timing)


def test_to_trace_gives_every_turn_its_timing():
    rows = [
        _row(0, 0, 20), _row(0, 1, 20),                           # no timing
        _row(1, 0, 20, workload="agent"),
        _row(1, 1, 20, workload="agent", think_mean=1.0),
        _row(2, 0, 20, workload="coding"),
        _row(2, 1, 20, workload="coding", delay=3.5),
        _row(3, 0, 20, workload="api", arrival_time=5.0),
        _row(3, 1, 20, workload="api", arrival_time=30.0),
        _row(4, 0, 20), _row(4, 1, 200),                          # too long
    ]
    trace = prepare.to_trace(rows, "chat", context=100, rate=2.0, seed=0)
    convs = {c["source_index"]: c for c in trace["conversations"]}
    chat = convs[0]["turns"]
    assert [t["request_id"] for t in chat] == ["chat.0.0", "chat.0.1"]
    assert chat[0]["arrival_s"] > 0 and "think_s" in chat[1]
    assert "arrival_s" not in chat[1]
    assert convs[1]["workload"] == "agent" and convs[1]["turns"][1]["think_s"] > 0
    assert convs[2]["turns"][1]["think_s"] == 3.5
    api = convs[3]["turns"]
    assert api[0]["arrival_s"] == 5.0 and api[1]["arrival_s"] == 30.0
    assert "think_s" not in api[1]
    assert len(convs[4]["turns"]) == 1 and trace["conversations_cut"] == 1
    with pytest.raises(ValueError):
        prepare.to_trace(rows, "chat", rate=0)
    # max_sessions keeps the sessions that start first (trace time, then ID).
    few = prepare.to_trace(rows, "chat", context=100, max_sessions=2)
    assert [c["source_index"] for c in few["conversations"]] == [0, 1]


def test_to_trace_window_and_gap_cap():
    rows = [
        # starts at 5 s; steps 100 s apart (tool delays) -> capped at 30 s:
        # sent at 5, 35, 65, 95, ... ; the 120-second window keeps 4 steps
        *[_row(0, t, 20, workload="coding", arrival_time=5.0) if t == 0 else
          _row(0, t, 20, workload="coding", delay=100.0) for t in range(8)],
        # trace timestamps are kept as they are: 30 s is in, 130 s is out
        _row(1, 0, 20, workload="api", arrival_time=30.0),
        _row(1, 1, 20, workload="api", arrival_time=130.0),
        _row(2, 0, 20, workload="api", arrival_time=150.0),  # starts too late
    ]
    trace = prepare.to_trace(rows, "x", context=1000, duration=120.0,
                             max_gap=30.0)
    convs = {c["source_index"]: c["turns"] for c in trace["conversations"]}
    assert len(convs[0]) == 4 and all(t["think_s"] == 30.0 for t in convs[0][1:])
    assert [t["arrival_s"] for t in convs[1]] == [30.0]
    assert 2 not in convs
    assert trace["turns_outside_window"] == 4 + 1 + 1
    # Without a window or cap, nothing is dropped and delays are real.
    full = prepare.to_trace(rows, "x", context=1000)
    assert sum(len(c["turns"]) for c in full["conversations"]) == 11
    assert full["conversations"][0]["turns"][1]["think_s"] == 100.0


def test_chat_workload_from_a_milestone2_trace():
    import build_chat_workload as bcw
    trace = {"conversations": [
        {"turns": [{"request_id": "m2-5-0", "prompt_token_ids": [1, 2],
                    "response_token_ids": [3], "arrival_s": 1.0},
                   {"request_id": "m2-5-1", "prompt_token_ids": [1, 2, 3, 4],
                    "response_token_ids": [5], "think_s": 2.0}]},
        {"turns": [{"request_id": "m2-9-0", "prompt_token_ids": [6],
                    "response_token_ids": [7], "arrival_s": 3.0}]}]}
    rows = bcw.to_rows(trace)
    assert [(r["conv_id"], r["turn"]) for r in rows] == [(0, 0), (0, 1), (1, 0)]
    assert all(r["workload"] == "chat" for r in rows)
    # No timing: milestone3/prepare.py and the mixer give chat its own.
    assert not any("arrival_time" in r or "think_mean" in r for r in rows)


class _FakeResponse:

    def __init__(self, n):
        self.n = n

    def raise_for_status(self):
        pass

    async def aiter_lines(self):
        yield "data: " + json.dumps({"choices": [{"finish_reason": "length"}],
                                     "usage": {"completion_tokens": self.n}})
        yield "data: [DONE]"


class _FakeClient:
    """Answers every request at once and records when it was sent."""

    def __init__(self):
        self.sent = {}
        self.start = None

    def stream(self, method, url, headers, json):
        client = self

        class _Ctx:

            async def __aenter__(self):
                loop = asyncio.get_running_loop()
                client.sent[headers["X-Request-Id"]] = loop.time() - client.start
                return _FakeResponse(json["max_tokens"])

            async def __aexit__(self, *exc):
                return False

        return _Ctx()


def test_replay_waits_for_think_time_and_trace_time():
    from milestone2.run import replay
    convs = [{"source_index": 0, "source_id": "api.0", "turns": [
        {"request_id": "api.0.0", "prompt_token_ids": [1],
         "response_token_ids": [2], "arrival_s": 0.0},
        # think time says 0.05 s, the trace says not before 0.3 s
        {"request_id": "api.0.1", "prompt_token_ids": [1],
         "response_token_ids": [2], "think_s": 0.05, "arrival_s": 0.3}]},
        {"source_index": 1, "source_id": "agent.1", "turns": [
            {"request_id": "agent.1.0", "prompt_token_ids": [1],
             "response_token_ids": [2], "arrival_s": 0.0},
            {"request_id": "agent.1.1", "prompt_token_ids": [1],
             "response_token_ids": [2], "think_s": 0.1}]}]
    client = _FakeClient()

    async def go():
        client.start = asyncio.get_running_loop().time()
        return await replay(client, "m", convs, "multi")

    rows = asyncio.run(go())
    assert len(rows) == 4
    assert client.sent["api.0.1"] >= 0.3
    assert 0.1 <= client.sent["agent.1.1"] < 0.3


# --------------------------------------------------------- offline simulator


def _req(idx, conv, prompt, resp=(), t0=0.0, t1=0.0, wl="w"):
    return offline.Req(idx, conv, wl, t0, t1, 16 * len(prompt), list(prompt),
                       list(resp))


def _random_reqs(seed=0, n=300):
    rng = random.Random(seed)
    reqs, t = [], 0.0
    for i in range(n):
        t += rng.expovariate(5)
        root = rng.randrange(6)
        prompt = [(root,)] + [(root, rng.randrange(40), k)
                              for k in range(rng.randrange(1, 6))]
        reqs.append(_req(i, f"c{root}", prompt, t0=t, t1=t + 0.05,
                         wl=f"w{root % 2}"))
    return reqs


def test_offline_ward_with_one_class_equals_lru():
    reqs = _random_reqs()
    for capacity in (8, 20, 60):
        lru = offline.simulate(reqs, capacity, "LRU", 16)
        one = offline.simulate(reqs, capacity, "WARD:cls=none,share=0", 16)
        assert one["token_hit_rate"] == pytest.approx(lru["token_hit_rate"])


def test_belady_is_an_upper_bound():
    reqs = _random_reqs(seed=1)
    nxt = offline.next_use_index(reqs)
    for capacity in (8, 20):
        best = offline.simulate(reqs, capacity, "BELADY", 16, nxt)
        for policy in ("LRU", "FIFO", "LFU", "WARD"):
            res = offline.simulate(reqs, capacity, policy, 16)
            assert best["token_hit_rate"] >= res["token_hit_rate"] - 1e-9


def test_offline_decode_blocks_fill_while_the_request_runs():
    # 1 prompt block, 65 response tokens: 64 decoded = 4 blocks, filling at
    # t = 2, 4, 6, 8 of a request running from 0 to 8.
    long = offline.Req(0, "a", "w", 0.0, 8.0, 16, ["p"], ["r1", "r2", "r3", "r4"],
                       rlen=65)
    assert long.fill_times(16) == pytest.approx([2.0, 4.0, 6.0, 8.0])
    # A request at t = 5 already hits the first two decoded blocks.
    other = _req(1, "b", ["p", "r1", "r2", "z"], t0=5.0, t1=5.5)
    res = offline.simulate([long, other], 100, "LRU", 16)
    # (cached only at finish, it would hit just "p": 16 / 80)
    assert res["token_hit_rate"] == pytest.approx(3 * 16 / (16 + 64))
    # Those blocks take room while decoding: with 4 slots (1 prompt, 2
    # decoded, 1 partly filled) the request at t = 5 can't cache its own.
    res = offline.simulate([long, other], 4, "LRU", 16)
    assert res["overflow"] > 0


def test_offline_hits_need_a_contiguous_prefix():
    cache = offline.Cache(4, "FIFO")  # 3 blocks + the partly filled one
    first = _req(0, "a", ["x1", "x2", "x3"])
    _, pins = cache.arrive(first, 0.0)
    cache.finish(first, pins, 1.0)
    other = _req(1, "b", ["y1"])
    _, pins = cache.arrive(other, 2.0)  # FIFO evicts x1, the oldest
    cache.finish(other, pins, 3.0)
    hit, _ = cache.arrive(_req(2, "a", ["x1", "x2", "x3"]), 4.0)
    assert "x2" in cache.blocks and hit == 0


def test_offline_load_requests_uses_the_engine_run(tmp_path):
    trace = {"app": "chat", "conversations": [{"source_id": "chat.0",
                                              "workload": "chat", "turns": [
        {"request_id": "chat.0.0", "prompt_token_ids": list(range(40)),
         "response_token_ids": list(range(100, 130))},
        {"request_id": "chat.0.1", "prompt_token_ids": list(range(80)),
         "response_token_ids": [1]}]}]}
    (tmp_path / "requests.json").write_text(json.dumps([
        {"request_id": "cmpl-chat.0.0-0", "sent_s": 1.0, "finished_s": 2.0}]))
    reqs = offline.load_requests(trace, tmp_path, 16)
    assert len(reqs) == 1  # turn 1 wasn't replayed
    req = reqs[0]
    assert (req.t0, req.t1, req.plen) == (1.0, 2.0, 40)
    # 40 prompt + 29 decoded tokens = 69 computed: 2 prompt + 2 decode blocks
    assert len(req.prompt) == 2 and len(req.resp) == 2

    # With the server's log, a request starts when its prefill was
    # scheduled (it queued 3 s here), on the server's monotonic clock.
    (tmp_path / "requests.json").write_text(json.dumps([
        {"request_id": "cmpl-chat.0.0-0", "sent_s": 1.0, "finished_s": 2.0,
         "finished_monotonic": 1007.5}]))
    (tmp_path / "cache.jsonl").write_text(json.dumps(
        {"event": "prefill", "time_s": 1004.0,
         "request_id": "cmpl-chat.0.0-0", "prompt_tokens": 40,
         "block_size": 16, "hits": []}) + "\n")
    req = offline.load_requests(trace, tmp_path, 16)[0]
    assert (req.t0, req.t1) == (1004.0, 1007.5)


# --------------------------------------------------------- workload builders


class DummyTokenizer:
    """Whitespace tokenizer with a ChatML-like template."""

    def __init__(self):
        self.vocab = {}

    def encode(self, text, add_special_tokens=True):
        return [self.vocab.setdefault(w, len(self.vocab)) for w in text.split()]

    def apply_chat_template(self, messages, tokenize=False,
                            add_generation_prompt=False):
        s = "<sys> be helpful "
        for m in messages:
            s += f"<{m['role']}> {m['content']} <end> "
        return s + ("<assistant> " if add_generation_prompt else "")


def test_synthetic_tokens_are_deterministic_and_distinct():
    a = wc.synthetic_tokens("ns", 5, 16)
    assert a == wc.synthetic_tokens("ns", 5, 16)
    assert a != wc.synthetic_tokens("ns", 6, 16)
    assert a != wc.synthetic_tokens("other", 5, 16)
    assert all(wc._TOK_LO <= t < wc._TOK_HI for t in a)


def test_agent_steps_extend_previous_steps():
    tok = DummyTokenizer()
    turns = bab.normalise([
        {"from": "human", "value": "task: find the key"},
        {"from": "gpt", "value": "Action: look"},
        {"from": "human", "value": "Observation: a key"},
        {"from": "gpt", "value": "Action: take key"}])
    system = bab.system_prompt(tok, "alfworld", [turns], 10_000)
    reqs = bab.build_requests(tok, system, turns, 3, "alfworld", 10_000, 1.5)
    assert [r["turn"] for r in reqs] == [0, 1]
    assert reqs[1]["think_mean"] == 1.5 and "think_mean" not in reqs[0]
    p0 = reqs[0]["prompt_token_ids"] + reqs[0]["response_token_ids"]
    assert reqs[1]["prompt_token_ids"][:len(p0)] == p0
    assert all(r["workload"] == "agent" for r in reqs)


def _cc_entry(kind, t, content, mid=None, **kw):
    e = {"type": kind, "timestamp": f"2025-01-01T00:00:{t:06.3f}Z",
         "message": {"role": kind, "content": content}}
    if mid:
        e["message"]["id"] = mid
    e.update(kw)
    return e


def test_ccbench_groups_calls_and_uses_tool_time_as_delay():
    entries = [
        _cc_entry("user", 0, "build a game"),
        _cc_entry("assistant", 1, [{"type": "text", "text": "plan"}], "m1"),
        _cc_entry("assistant", 2, [{"type": "tool_use", "name": "Write",
                                    "input": {"f": "a"}}], "m1"),
        _cc_entry("user", 9, [{"type": "tool_result", "content": "ok"}]),
        _cc_entry("assistant", 11, [{"type": "text", "text": "done"}], "m2"),
        _cc_entry("assistant", 12, [{"type": "text", "text": "x"}], "s",
                  isSidechain=True),
    ]
    items = bcc.parse_session(entries)
    assert [k for k, *_ in items] == ["msg", "call", "msg", "call"]
    tok = DummyTokenizer()
    sys_ids = [900001] * 5
    reqs = bcc.build_requests(tok, items, sys_ids, 0, "frontend", 10_000,
                              300.0)
    assert len(reqs) == 2 and "delay" not in reqs[0]
    assert reqs[1]["delay"] == pytest.approx(7.0)  # tool ran 2 s -> 9 s
    p0 = reqs[0]["prompt_token_ids"] + reqs[0]["response_token_ids"]
    assert reqs[1]["prompt_token_ids"][:len(p0)] == p0


def test_bailian_sessions_and_responses_follow_the_next_turn():
    rows = [
        {"chat_id": 1, "parent_chat_id": -1, "timestamp": 1.0,
         "input_length": 40, "output_length": 20, "type": "text",
         "turn": 1, "hash_ids": [0, 1, 2]},
        {"chat_id": 2, "parent_chat_id": 1, "timestamp": 30.0,
         "input_length": 70, "output_length": 5, "type": "text",
         "turn": 2, "hash_ids": [0, 1, 7, 8, 9]},
        {"chat_id": 3, "parent_chat_id": -1, "timestamp": 2.0,
         "input_length": 20, "output_length": 3, "type": "api",
         "turn": 1, "hash_ids": [0, 5]},
        {"chat_id": 4, "parent_chat_id": -1, "timestamp": 99.0,
         "input_length": 16, "output_length": 3, "type": "api",
         "turn": 1, "hash_ids": [6]},
    ]
    out = bbt.build(rows, "bailian_x", 0.0, 60.0, 1.0, None, 10_000)
    assert len(out) == 3  # chat 4 is outside the window
    a, b = [r for r in out if r["conv_id"] == out[0]["conv_id"]]
    assert b["arrival_time"] == 30.0 and len(a["prompt_token_ids"]) == 40
    full = a["prompt_token_ids"] + a["response_token_ids"]
    assert b["prompt_token_ids"][:len(full)] == full


def test_mixer_interleaves_sessions_with_unique_ids():
    chat = [{"conv_id": c, "turn": t, "prompt_token_ids": [c],
             "response_token_ids": [1]} for c in range(30) for t in range(2)]
    api = [{"conv_id": c, "turn": 0, "workload": "bailian_api",
            "arrival_time": float(c), "prompt_token_ids": [c],
            "response_token_ids": [1]} for c in range(10)]
    out = bmw.mix([("chat", chat, 2.0), ("bailian_api", api, None)], 8.0, 0)
    assert {r["workload"] for r in out} == {"chat", "bailian_api"}
    firsts = [r for r in out if r["turn"] == 0]
    assert len({r["conv_id"] for r in firsts}) == len(firsts)


# ------------------------------------------------------------ end to end


def test_online_two_workloads_with_ward(tmp_path):
    """Two workloads through a real simulator server with WARD and a
    simulated step time: every request completes, blocks are attributed to
    their request, and the analysis splits the run by workload."""
    from analyze import analyze_case
    from milestone2.run import run_case

    rows = []
    for conv, (app, base) in enumerate([("agent", 1000), ("chat", 3000)]):
        first = [base + i for i in range(40)]
        answer = [base + 500 + i for i in range(20)]
        rows.append({"conv_id": conv, "turn": 0, "workload": app,
                     "prompt_token_ids": first, "response_token_ids": answer})
        rows.append({"conv_id": conv, "turn": 1, "workload": app,
                     "think_mean": 0.05,
                     "prompt_token_ids": first + answer + [base + 900] * 8,
                     "response_token_ids": [base + 950] * 5})
    trace = prepare.to_trace(rows, "mixed", model="facebook/opt-125m",
                             context=128, rate=20.0)
    path = tmp_path / "mixed_ward"
    asyncio.run(run_case(path, trace, "multi", 8.0, 16, "WARD",
                         num_blocks=16,
                         server_args=["--simulator-step-time", "0.002"]))
    events = [json.loads(line) for line in (path / "cache.jsonl").open()]
    owners = {e["owner"] for e in events if e["event"] == "admit"}
    assert owners == {"cmpl-agent.0.0-0", "cmpl-agent.0.1-0",
                      "cmpl-chat.1.0-0", "cmpl-chat.1.1-0"}
    summaries, _, _, sources = analyze_case(path)
    scopes = {row["scope"]: row for row in summaries}
    assert set(scopes) == {"all", "agent", "chat"}
    # Turn 2 reuses turn 1's prompt and answer: 60 of its 68 tokens are in
    # 3 full blocks (48 tokens) ...
    assert scopes["agent"]["token_hit_rate"] > 0
    # ... all computed by the same conversation.
    assert sources["agent"] == {"same": 3, "other": 0}
