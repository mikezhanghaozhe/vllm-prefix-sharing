"""Tests for the M2 experiment scripts (no vLLM needed).

Run with:  pytest tests/simulator/test_m2_experiments.py -v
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

import analyze_run  # noqa: E402
import build_sharegpt_trace as bst  # noqa: E402
import client_simulator as cs  # noqa: E402


class DummyTokenizer:
    """Whitespace tokenizer with a ChatML-like template."""

    def __init__(self):
        self.vocab = {}

    def encode(self, text, add_special_tokens=True):
        return [self.vocab.setdefault(w, len(self.vocab))
                for w in text.split()]

    def apply_chat_template(self, messages, tokenize=False,
                            add_generation_prompt=False):
        s = "<sys> be helpful "
        for m in messages:
            s += f"<{m['role']}> {m['content']} <end> "
        return s + ("<assistant> " if add_generation_prompt else "")


CONVS = [
    {"conversations": [
        {"from": "human", "value": "hello there"},
        {"from": "gpt", "value": "hi how can I help"},
        {"from": "human", "value": "tell me a joke"},
        {"from": "gpt", "value": "why did the chicken cross"},
        {"from": "human", "value": "dangling question"}]},
    {"conversations": [{"from": "human", "value": "only one turn"},
                       {"from": "gpt", "value": "ok"}]},
    {"conversations": [{"from": "gpt", "value": "starts wrong"}]},
    {"conversations": [{"from": "human", "value": ""},
                       {"from": "gpt", "value": "empty user"}]},
]


def test_normalise_cleans_conversations():
    turns = bst.normalise(CONVS[0])
    assert [r for r, _ in turns] == ["user", "assistant"] * 2  # dangling cut
    assert bst.normalise(CONVS[2]) is None
    assert bst.normalise(CONVS[3]) is None


def test_multi_turn_prompts_extend_previous_ones():
    tok = DummyTokenizer()
    reqs = bst.build_requests(tok, bst.normalise(CONVS[0]), 7, 4096, None)
    assert [r["turn"] for r in reqs] == [0, 1] and reqs[0]["conv_id"] == 7
    p0, p1 = reqs[0]["prompt_token_ids"], reqs[1]["prompt_token_ids"]
    r0 = reqs[0]["response_token_ids"]
    # turn 1's prompt = turn 0's prompt + turn 0's response + more (the
    # chat template keeps the history verbatim)
    assert p1[:len(p0)] == p0
    assert p1[len(p0):len(p0) + len(r0)] == r0


def test_context_limit_cuts_the_conversation():
    tok = DummyTokenizer()
    reqs = bst.build_requests(tok, bst.normalise(CONVS[0]), 0, 22, None)
    assert len(reqs) == 1
    assert bst.build_requests(tok, bst.normalise(CONVS[0]), 0, 4096, 1)[-1][
        "turn"] == 0


def test_build_samples_requested_number():
    convs = bst.build(DummyTokenizer(), CONVS, 2, 4096, None, seed=0)
    assert len(convs) == 2
    assert sorted(c[0]["conv_id"] for c in convs) == [0, 1]


# ------------------------------------------------------------ client


def test_arrivals_are_a_poisson_process():
    convs = {i: [{"conv_id": i, "turn": 0}] for i in range(4000)}
    t = cs.arrival_times(list(convs), 5.0, random.Random(1), convs)
    times = [t[i] for i in range(4000)]
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert times == sorted(times)
    assert abs(sum(gaps) / len(gaps) - 1 / 5.0) < 0.02


def test_trace_timestamps_override_poisson():
    convs = {0: [{"conv_id": 0, "turn": 0, "arrival_time": 3.5}]}
    assert cs.arrival_times([0], 1.0, random.Random(0), convs) == {0: 3.5}


async def _fake_server(requests_seen):
    from aiohttp import web

    async def completions(request):
        body = await request.json()
        requests_seen.append(body)
        resp = web.StreamResponse(
            headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for i in range(3):
            await resp.write(("data: " + json.dumps(
                {"choices": [{"text": "x"}]}) + "\n\n").encode())
            await asyncio.sleep(0.01)
        await resp.write(("data: " + json.dumps(
            {"choices": [], "usage": {"completion_tokens": 3}}) +
            "\n\n").encode())
        await resp.write(b"data: [DONE]\n\n")
        return resp

    app = web.Application()
    app.router.add_post("/v1/completions", completions)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


def test_client_replays_conversations_in_order(tmp_path):
    wl = tmp_path / "w.jsonl"
    rows = [{"conv_id": c, "turn": t, "prompt_token_ids": [c, t, 9],
             "response_token_ids": [1, 2, 3]}
            for c in range(3) for t in range(2)]
    wl.write_text("".join(json.dumps(r) + "\n" for r in rows))

    async def go():
        seen = []
        runner, url = await _fake_server(seen)
        try:
            res = await cs.replay(url, "m", str(wl), rate=50.0,
                                  think_mean=0.02, seed=0,
                                  max_conversations=None)
        finally:
            await runner.cleanup()
        return seen, res

    seen, res = asyncio.run(go())
    assert len(res) == 6 and all(r["status"] == 200 for r in res)
    assert all(r["ttft"] is not None and r["completion_tokens"] == 3
               for r in res)
    assert sorted(b["prompt"] for b in seen) == sorted(
        r["prompt_token_ids"] for r in rows)
    assert all(b["max_tokens"] == 3 + 8 and b["stream"] for b in seen)
    # turn 1 of a conversation is sent after turn 0 has finished
    for c in range(3):
        mine = sorted((r for r in res if r["conv_id"] == c),
                      key=lambda r: r["turn"])
        assert mine[1]["t_send"] >= mine[0]["t_send"] + mine[0]["e2e"]


# ---------------------------------------------------------- analysis


def _synthetic_run(tmp_path, S=1.0):
    d = tmp_path / "run"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(
        {"block_size": 16, "eviction_policy": "lru", "prefix_caching": True,
         "cache_tokens": 1024, "time_scale": S, "workload_name": "w"}))
    ev = [{"e": "meta", "block_size": 16, "t": 0}]
    for i in range(10):
        hb = 0 if i < 3 else 2
        ev.append({"e": "r", "t": i, "id": f"r{i}", "conv": i % 3, "turn": i // 3,
                   "plen": 80, "cached": hb * 16, "nb": 5, "hb": hb,
                   "live": i * 2})
    for l in range(6):
        ev.append({"e": "c", "t": l, "l": l, "i": l, "k": 0})
    ev += [{"e": "h", "t": 5, "l": 0, "i": 0, "g": 2.0, "s": 1},
           {"e": "h", "t": 6, "l": 0, "i": 0, "g": 1.0, "s": 0},
           {"e": "h", "t": 7, "l": 1, "i": 1, "g": 4.0, "s": 1},
           {"e": "e", "t": 8, "l": 2, "n": 0}, {"e": "e", "t": 9, "l": 0, "n": 2},
           {"e": "end", "untracked_hits": 0, "evict_unknown": 0}]
    (d / "stats.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev)
                                   + '{"e":"h","t":1')  # truncated last line
    (d / "client.jsonl").write_text("".join(json.dumps(
        {"status": 200, "ttft": 0.1 * (i + 1), "e2e": 1.0}) + "\n"
        for i in range(10)))
    return str(d)


def test_summary_numbers(tmp_path):
    s = analyze_run.summarize_run(_synthetic_run(tmp_path, S=2.0))
    assert s["n_requests"] == 10
    assert s["token_hit_rate"] == pytest.approx(7 * 32 / 800)
    assert s["blocks_created"] == 6
    assert s["frac_blocks_never_hit"] == pytest.approx(4 / 6)
    assert s["max_hits_per_block"] == 2
    assert s["gap_p50"] == pytest.approx(2.0 * 2.0)  # scaled by time_scale
    assert s["frac_hits_same_conversation"] == pytest.approx(2 / 3)
    assert s["evictions"] == 2 and s["frac_evicted_never_hit"] == 0.5
    assert s["ttft_p50"] == pytest.approx(0.55 * 2.0)


def test_compare_writes_all_figures(tmp_path):
    pytest.importorskip("matplotlib")
    a = _synthetic_run(tmp_path)
    analyze_run.compare({"single": a, "multi": a}, str(tmp_path / "figs"))
    names = os.listdir(tmp_path / "figs")
    assert len([n for n in names if n.endswith(".png")]) == 8
