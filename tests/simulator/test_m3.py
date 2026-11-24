"""Tests for Milestone 3: workload builders, the WARD eviction policy, the
offline cache simulator and the tracker metadata WARD relies on.

Run with:  pytest tests/simulator/test_m3.py -v
(The engine-level checks of WARD are in test_prefix_tracker.py, which runs
its engine tests for every policy including ward.)
"""
import asyncio
import json
import os
import random
import sys

import pytest

sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "..", "experiments"))

import build_agentbank_trace as bab  # noqa: E402
import build_bailian_trace as bbt  # noqa: E402
import build_ccbench_trace as bcc  # noqa: E402
import build_mixed_workload as bmw  # noqa: E402
import client_simulator as cs  # noqa: E402
import offline_cache_sim as ocs  # noqa: E402
import workload_common as wc  # noqa: E402
from test_m2_experiments import DummyTokenizer, _fake_server  # noqa: E402

from vllm.core import sim_evictors, ward  # noqa: E402
from vllm.core.sim_evictors import WARDEvictor  # noqa: E402
from vllm.prefix_tracker import PrefixCacheTracker  # noqa: E402

# ------------------------------------------------------------ WARD model


def test_bucket_edges():
    assert ward.bucket(0.0) == 0 and ward.bucket(0.1) == 0
    assert ward.bucket(0.125) == 1 and ward.bucket(0.26) == 2
    assert ward.bucket(1e9) == ward.NUM_BUCKETS - 1
    assert all(ward.bucket(a) <= ward.bucket(b)
               for a, b in zip([0.2, 1, 7, 90], [0.3, 2, 9, 200]))


def test_density_prefers_class_reused_soon():
    m = ward.WardModel(prior=0)
    for _ in range(50):
        m.on_reuse("agent", 0.5)  # reused after half a second
        m.on_reuse("chat", 20.0)  # reused after twenty seconds
    assert m.density("agent", 0.1) > m.density("chat", 0.1)
    # an agent block idle for 5 s is past every observed agent reuse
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
    assert m.classes["c"].evict[ward.bucket(2.0)] == 1
    assert m.on_recreate(42, now=40.0)
    h = m.classes["c"]
    assert sum(h.evict) == 0 and h.hit[ward.bucket(30.0)] == 1
    assert not m.on_recreate(42, now=50.0)  # only once
    assert m.stats["ghost_hits"] == 1


def test_memo_is_invalidated_by_updates():
    m = ward.WardModel(prior=0)
    m.on_reuse("x", 1.0)
    d1 = m.density("x", 0.1)
    for i in range(10):
        m.on_evict("x", 0.2, i, 0.0)
    assert m.density("x", 0.1) < d1


def test_root_classes_keep_the_most_frequent_first_blocks():
    rc = ward.RootClasses(top=2, refresh=1)
    for r in [1] * 5 + [2] * 3 + [3]:
        rc.observe(r)
    assert rc.classify(1) == 1 and rc.classify(2) == 2
    assert rc.classify(3) == "other" and rc.classify(None) == "other"


def test_policy_specs():
    assert sim_evictors.parse_policy("ward:cls=infer,share=0") == (
        "ward", {"cls": "infer", "share": "0"})
    assert sim_evictors.parse_policy("LRU") == ("lru", {})
    for bad in ["mru", "ward:k=3", "ward:cls=maybe", "lru:x=1"]:
        with pytest.raises(ValueError):
            sim_evictors.parse_policy(bad)


# --------------------------------------------------------- WARD evictor


class Life:

    def __init__(self, wl, shared=False, root=None):
        self.wl, self.shared, self.root = wl, shared, root
        self.lid, self.hits, self.parent, self.nchild = 0, 0, None, 0


class FakeTracker:

    def __init__(self):
        self.live = {}
        self.evicted = []
        self.roots = ward.RootClasses()

    def on_evict(self, h, now=None):
        self.evicted.append(h)
        self.live.pop(h, None)

    def root_class(self, root):
        return self.roots.classify(root)


class Clock:

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_ward_with_one_class_is_lru_with_deepest_first_ties():
    clock, trk = Clock(), FakeTracker()
    ev = WARDEvictor(options={"cls": "none", "share": "0"}, tracker=trk,
                     clock=clock)
    # (block id, hash, hashed tokens, last accessed)
    for b, h, n, t in [(1, 11, 16, 5.0), (2, 12, 32, 5.0), (3, 13, 16, 1.0),
                       (4, 14, 48, 9.0)]:
        trk.live[h] = Life("w")
        ev.add(b, h, n, t)
    clock.t = 10.0
    order = [ev.evict()[0] for _ in range(4)]
    assert order == [3, 2, 1, 4]  # oldest first; ties: longest prefix first
    with pytest.raises(ValueError):
        ev.evict()


def test_ward_evicts_from_the_class_least_likely_to_be_reused():
    clock, trk = Clock(), FakeTracker()
    model = ward.WardModel(prior=0)
    for _ in range(100):
        model.on_reuse(("agent", False), 0.5)
        model.on_reuse(("chat", False), 30.0)
    ev = WARDEvictor(model, {"cls": "tag"}, tracker=trk, clock=clock)
    trk.live[1] = Life("chat")
    trk.live[2] = Life("agent")
    ev.add(10, 1, 16, 0.0)  # chat block, idle longest
    ev.add(20, 2, 16, 4.0)  # agent block, idle 6 s: its trajectory is over
    clock.t = 10.0
    assert ev.evict() == (20, 2)  # LRU would have evicted the chat block
    assert trk.evicted == [2]


def test_ward_learns_from_reuse_and_supports_update():
    clock, trk = Clock(), FakeTracker()
    ev = WARDEvictor(options={"cls": "tag"}, tracker=trk, clock=clock)
    trk.live[5] = Life("x", shared=True)
    ev.add(1, 5, 16, 0.0)
    ev.update(1, 2.0)
    clock.t = 3.0
    ev.remove(1)
    assert ev.num_blocks == 0
    assert ev.model.classes[("x", True)].hit[ward.bucket(1.0)] == 1
    with pytest.raises(ValueError):
        ev.remove(1)


def test_ward_heaps_stay_bounded():
    clock, trk = Clock(), FakeTracker()
    ev = WARDEvictor(options={"cls": "none"}, tracker=trk, clock=clock)
    for i in range(20_000):
        trk.live[i] = Life("w")
        ev.add(i % 10, i, 16, float(i))
        ev.remove(i % 10)
    assert sum(len(h) for h in ev._heaps.values()) < 5000


def test_install_ward_hooks_ghosts_into_tracker(tmp_path):
    from vllm.core.block import prefix_caching_block as pcb
    old = pcb.make_evictor
    trk = PrefixCacheTracker(4, None, hash_fn=lambda f, p, ids: hash(
        (f, p, tuple(ids))))
    try:
        sim_evictors.install("ward:cls=infer", trk)
        ev = pcb.make_evictor()
        assert isinstance(ev, WARDEvictor) and ev.cls_mode == "infer"
        assert trk.create_hooks == [ev.model.on_recreate]
    finally:
        pcb.make_evictor = old
        sim_evictors._tracker = None


# ------------------------------------------------- tracker metadata


class FakeSeq:

    def __init__(self, prompt):
        self.prompt = list(prompt)

    def get_num_computed_tokens(self):
        return 0

    def get_token_ids(self):
        return list(self.prompt)


def test_tracker_records_workload_chain_and_sharing(tmp_path):
    path = tmp_path / "s.jsonl"
    trk = PrefixCacheTracker(4, str(path), hash_fn=lambda f, p, ids: hash(
        (f, p, tuple(ids))))
    shared = [1, 2, 3, 4]
    trk.on_prompt_step("a", {"conv_id": 0, "workload": "chat"},
                       {0: FakeSeq(shared + [5, 6, 7, 8])}, 0, 1.0)
    trk.on_prompt_step("b", {"conv_id": 1, "workload": "chat"},
                       {0: FakeSeq(shared + [9, 9, 9, 9])}, 1, 2.0)
    root = next(h for h, l in trk.live.items() if l.parent is None)
    assert trk.live[root].nchild == 2  # both second blocks hang off it
    assert trk.live[root].shared  # hit by another conversation
    assert all(l.wl == "chat" and l.root == root for l in trk.live.values())
    child = next(h for h, l in trk.live.items() if l.parent == root)
    trk.on_evict(child, 3.0)
    assert trk.live[root].nchild == 1
    trk.close()
    ev = [json.loads(l) for l in open(path)]
    assert {e.get("w") for e in ev if e["e"] in "rc"} == {"chat"}


# ---------------------------------------------------- offline simulator


def _random_reqs(n=300, seed=0, bs=4):
    rng = random.Random(seed)
    rows, t = [], 0.0
    for i in range(n):
        conv = rng.randrange(25)
        base = [conv] * bs * rng.randrange(1, 4)
        prompt = [7] * bs + base + [rng.randrange(50) for _ in range(6)]
        t += rng.expovariate(2.0)
        resp = ocs.chain_hashes(prompt + [1] * bs, bs)
        ph = ocs.chain_hashes(prompt, bs)
        rows.append(ocs.Req(i, conv, 0, "ab"[conv % 2], t, t + 0.3,
                            len(prompt), ph, resp[len(ph):]))
    return rows


def test_offline_ward_with_one_class_equals_lru():
    reqs = _random_reqs()
    for cap in (6, 12, 30):
        a = ocs.simulate(reqs, cap, "lru", 4)
        b = ocs.simulate(reqs, cap, "ward:cls=none,share=0", 4)
        assert a["token_hit_rate"] == b["token_hit_rate"]
        assert a["evictions"] == b["evictions"]


def test_belady_is_an_upper_bound():
    reqs = _random_reqs(seed=3)
    nu = ocs.next_use_index(reqs)
    for cap in (6, 12, 30):
        best = ocs.simulate(reqs, cap, "belady", 4, nu)["token_hit_rate"]
        for p in ("lru", "lfu", "fifo", "ward", "ward:cls=infer"):
            assert ocs.simulate(reqs, cap, p, 4)["token_hit_rate"] <= best
    unlimited = ocs.simulate(reqs, 1 << 30, "lru", 4)["token_hit_rate"]
    assert ocs.simulate(reqs, 1 << 30, "belady", 4,
                        nu)["token_hit_rate"] == unlimited


def test_offline_hits_need_a_contiguous_prefix():
    bs = 2
    a = [1, 2, 3, 4, 5, 6]
    b = [1, 2, 9, 9, 5, 6]  # block 2 has the same tokens, other prefix
    mk = lambda i, p, t: ocs.Req(i, i, 0, "w", t, t + 1, len(p),
                                 ocs.chain_hashes(p, bs), [])
    res = ocs.simulate([mk(0, a, 0.0), mk(1, a, 5.0), mk(2, b, 9.0)], 100,
                       "lru", bs)
    # request 1 hits 3 blocks, request 2 only block 0
    assert res["token_hit_rate"] == pytest.approx((3 + 1) * bs / 18)


def test_offline_load_requests_uses_run_timing(tmp_path):
    wl = tmp_path / "w.jsonl"
    wl.write_text("".join(json.dumps(
        {"conv_id": c, "turn": 0, "workload": "x",
         "prompt_token_ids": list(range(40)),
         "response_token_ids": [1] * 20}) + "\n" for c in range(2)))
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"time_scale": 2.0}))
    (run / "client.jsonl").write_text(
        json.dumps({"conv_id": 0, "turn": 0, "t_send": 100.0, "e2e": 1.0,
                    "status": 200}) + "\n" +
        json.dumps({"conv_id": 1, "turn": 0, "t_send": 103.0, "e2e": 1.0,
                    "status": 200}) + "\n")
    reqs = ocs.load_requests(str(wl), str(run), 16)
    assert [(r.t0, r.t1) for r in reqs] == [(0.0, 2.0), (6.0, 8.0)]
    assert len(reqs[0].prompt) == 2 and len(reqs[0].resp) == 1


# ---------------------------------------------------------- builders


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


def test_agentbank_build_holds_out_demos_and_shares_system_per_task():
    tok = DummyTokenizer()
    traj = lambda i: [{"from": "human", "value": f"task {i}"},
                      {"from": "gpt", "value": f"act {i}"}]
    per_task = {"a": [traj(i) for i in range(5)],
                "b": [traj(i + 10) for i in range(5)]}
    convs = bab.build(tok, per_task, 4, 1, 10_000, 10_000, 1.0, 0)
    assert len(convs) == 4
    by_task = {}
    for c in convs:
        by_task.setdefault(c[0]["task"], []).append(c[0]["prompt_token_ids"])
    for prompts in by_task.values():  # same system prompt within a task
        n = len(tok.encode(tok.apply_chat_template([{"role": "system",
                                                     "content": "x"}])))
        assert len({tuple(p[:n]) for p in prompts}) == 1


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
    assert "plan" in items[1][1] and "<tool_call>" in items[1][1]
    tok = DummyTokenizer()
    sys_ids = [900001] * 5
    reqs = bcc.build_requests(tok, items, sys_ids, 0, "frontend", 10_000,
                              300.0)
    assert len(reqs) == 2 and "delay" not in reqs[0]
    assert reqs[1]["delay"] == pytest.approx(7.0)  # tool ran 2 s -> 9 s
    for r in reqs:  # the shared system block sits in every prompt
        p = r["prompt_token_ids"]
        assert any(p[i:i + 5] == sys_ids for i in range(len(p)))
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
    assert (a["turn"], b["turn"]) == (0, 1)
    assert b["arrival_time"] == 30.0 and len(a["prompt_token_ids"]) == 40
    # turn 1's prompt continues turn 0's prompt + response
    full = a["prompt_token_ids"] + a["response_token_ids"]
    assert b["prompt_token_ids"][:len(full)] == full
    # requests starting with the same hash id share their first block
    other = next(r for r in out if r["task"] == "api")
    assert other["prompt_token_ids"][:16] == a["prompt_token_ids"][:16]


def test_mixer_interleaves_sessions_with_unique_ids():
    chat = [{"conv_id": c, "turn": t, "prompt_token_ids": [c],
             "response_token_ids": [1]} for c in range(30) for t in range(2)]
    api = [{"conv_id": c, "turn": 0, "workload": "bailian_api",
            "arrival_time": float(c), "prompt_token_ids": [c],
            "response_token_ids": [1]} for c in range(10)]
    out = bmw.mix([("chat", chat, 2.0), ("bailian_api", api, None)], 8.0, 0)
    assert {r["workload"] for r in out} == {"chat", "bailian_api"}
    assert sum(r["workload"] == "bailian_api" for r in out) == 8
    firsts = [r for r in out if r["turn"] == 0]
    assert len({r["conv_id"] for r in firsts}) == len(firsts)
    starts = [r["arrival_time"] for r in firsts]
    assert starts == sorted(starts) and max(starts) < 8.0
    with pytest.raises(ValueError):
        bmw.mix([("chat", chat, None)], 8.0, 0)
    assert bmw.parse_component("a=data/x.jsonl:0.5") == ("a", "data/x.jsonl",
                                                         0.5)
    assert bmw.parse_component("a=data/x.jsonl") == ("a", "data/x.jsonl",
                                                     None)


# -------------------------------------------------------------- client


def test_gap_before_uses_per_request_timing():
    rng = random.Random(0)
    assert cs.gap_before({"delay": 4.0}, 10.0, rng, time_scale=2.0) == 2.0
    gaps = [cs.gap_before({"think_mean": 1.0}, 10.0, rng)
            for _ in range(4000)]
    assert sum(gaps) / len(gaps) == pytest.approx(1.0, rel=0.1)
    assert cs.gap_before({}, 0.0, rng) == 0.0


def test_client_honours_delay_and_trace_times(tmp_path):
    wl = tmp_path / "w.jsonl"
    rows = [{"conv_id": 0, "turn": 0, "arrival_time": 0.0,
             "prompt_token_ids": [1], "response_token_ids": [1]},
            {"conv_id": 0, "turn": 1, "arrival_time": 0.4,
             "prompt_token_ids": [2], "response_token_ids": [1]},
            {"conv_id": 1, "turn": 0, "prompt_token_ids": [3],
             "response_token_ids": [1]},
            {"conv_id": 1, "turn": 1, "delay": 0.3, "prompt_token_ids": [4],
             "response_token_ids": [1], "workload": "coding"}]
    wl.write_text("".join(json.dumps(r) + "\n" for r in rows))

    async def go():
        seen = []
        runner, url = await _fake_server(seen)
        try:
            return await cs.replay(url, "m", str(wl), rate=100.0,
                                   think_mean=5.0, seed=0,
                                   max_conversations=None)
        finally:
            await runner.cleanup()

    res = asyncio.run(go())
    by = {(r["conv_id"], r["turn"]): r for r in res}
    t0 = min(r["t_send"] for r in res)
    assert by[(0, 1)]["t_send"] - t0 >= 0.39  # trace time, not think time
    done = by[(1, 0)]["t_send"] + by[(1, 0)]["e2e"]
    assert 0.29 <= by[(1, 1)]["t_send"] - done < 2.0  # exact delay
    assert by[(1, 1)]["workload"] == "coding"
