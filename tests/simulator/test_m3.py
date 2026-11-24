"""Tests for Milestone 3, Task 1: workload builders, the client's
per-request timing, the offline cache simulator and the tracker's workload
tags.

Run with:  pytest tests/simulator/test_m3.py -v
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
import client_simulator as cs  # noqa: E402
import offline_cache_sim as ocs  # noqa: E402
import workload_common as wc  # noqa: E402
from test_m2_experiments import DummyTokenizer, _fake_server  # noqa: E402

from vllm.prefix_tracker import PrefixCacheTracker  # noqa: E402

# ------------------------------------------------- tracker metadata


class FakeSeq:

    def __init__(self, prompt):
        self.prompt = list(prompt)

    def get_num_computed_tokens(self):
        return 0

    def get_token_ids(self):
        return list(self.prompt)


def test_tracker_tags_requests_and_blocks_with_their_workload(tmp_path):
    path = tmp_path / "s.jsonl"
    trk = PrefixCacheTracker(4, str(path), hash_fn=lambda f, p, ids: hash(
        (f, p, tuple(ids))))
    shared = [1, 2, 3, 4]
    trk.on_prompt_step("a", {"conv_id": 0, "workload": "chat"},
                       {0: FakeSeq(shared + [5, 6, 7, 8])}, 0, 1.0)
    trk.on_prompt_step("b", {"conv_id": 1, "workload": "agent"},
                       {0: FakeSeq(shared + [9, 9, 9, 9])}, 1, 2.0)
    trk.on_prompt_step("c", {"conv_id": 2},  # untagged (e.g. ShareGPT)
                       {0: FakeSeq([7, 7, 7, 7])}, 0, 3.0)
    trk.close()
    ev = [json.loads(l) for l in open(path)]
    assert [e.get("w") for e in ev if e["e"] == "r"] == ["chat", "agent",
                                                         None]
    # a block carries the workload of the request that created it
    assert [e.get("w") for e in ev if e["e"] == "c"] == ["chat", "chat",
                                                         "agent", None]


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


def test_offline_policies_differ_under_pressure_and_agree_without_it():
    reqs = _random_reqs()
    rates = {p: ocs.simulate(reqs, 6, p, 4)["token_hit_rate"]
             for p in ("lru", "lfu", "fifo")}
    assert len(set(rates.values())) > 1
    big = {p: ocs.simulate(reqs, 1 << 30, p, 4)["token_hit_rate"]
           for p in ("lru", "lfu", "fifo")}
    assert len(set(big.values())) == 1
    with pytest.raises(ValueError):
        ocs.simulate(reqs, 6, "ward", 4)


def test_belady_is_an_upper_bound():
    reqs = _random_reqs(seed=3)
    nu = ocs.next_use_index(reqs)
    for cap in (6, 12, 30):
        best = ocs.simulate(reqs, cap, "belady", 4, nu)["token_hit_rate"]
        for p in ("lru", "lfu", "fifo"):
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
