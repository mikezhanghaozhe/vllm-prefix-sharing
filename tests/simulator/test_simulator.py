"""Tests for the trace-driven simulator (vllm/simulator.py).

Run with:  pytest tests/simulator -v
"""
import json
import os
import socket
import subprocess
import sys
import time

import pytest
import requests

from vllm import EngineArgs, LLMEngine, SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.simulator import Simulator
from vllm.transformers_utils.tokenizer import get_tokenizer
from vllm.utils import GiB_bytes
from vllm.worker.cache_engine import CacheEngine

os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")

MODEL = "facebook/opt-125m"
CHAT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

TRACE = [
    {
        "prompt": "What is the capital of France?",
        "response": " The capital of France is Paris."
    },
    {
        "prompt": "Tell me a joke.",
        "response": " Why did the chicken cross the road? To get to the "
        "other side."
    },
]


def write_trace(path, entries):
    with open(path, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")
    return str(path)


@pytest.fixture
def trace_path(tmp_path):
    return write_trace(tmp_path / "trace.jsonl", TRACE)


@pytest.fixture(scope="module")
def tokenizer():
    return get_tokenizer(MODEL)


def run_to_completion(engine, prompts, sampling_params=None):
    """Add all prompts, step until done. Returns ({request_id: output},
    number of engine steps)."""
    sampling_params = sampling_params or SamplingParams(max_tokens=64)
    for i, prompt in enumerate(prompts):
        engine.add_request(str(i), prompt, sampling_params)
    outputs, steps = {}, 0
    while engine.has_unfinished_requests():
        for out in engine.step():
            if out.finished:
                outputs[out.request_id] = out
        steps += 1
    return outputs, steps


def make_engine(**kwargs):
    kwargs.setdefault("model", MODEL)
    return LLMEngine.from_engine_args(EngineArgs(**kwargs))


# ----------------------------------------------------------- Simulator unit


def test_next_token_follows_response_then_eos(tokenizer, trace_path):
    sim = Simulator(trace_path, tokenizer)
    prompt_ids = tokenizer.encode(TRACE[0]["prompt"])
    expected = tokenizer.encode(TRACE[0]["response"],
                                add_special_tokens=False)

    generated = [
        sim.next_token("r", prompt_ids, i) for i in range(len(expected))
    ]
    assert generated == expected
    assert sim.next_token("r", prompt_ids, len(expected)) == \
        tokenizer.eos_token_id


def test_repeated_prompts_are_served_in_trace_order(tmp_path, tokenizer):
    path = write_trace(tmp_path / "t.jsonl", [
        {"prompt": "hello", "response": " first"},
        {"prompt": "hello", "response": " second"},
    ])
    sim = Simulator(path, tokenizer)
    ids = tokenizer.encode("hello")
    first = tokenizer.encode(" first", add_special_tokens=False)
    second = tokenizer.encode(" second", add_special_tokens=False)
    assert sim.next_token("1", ids, 0) == first[0]
    assert sim.next_token("2", ids, 0) == second[0]
    # A request keeps its response for its whole lifetime.
    assert sim.next_token("1", ids, 0) == first[0]
    # The trace has no third "hello".
    assert sim.next_token("3", ids, 0) == tokenizer.eos_token_id


def test_request_id_entries_keep_identical_prompts_apart(tmp_path, tokenizer):
    """Two entries share a prompt but not a response. Matching by prompt
    would give the request that arrives first the first entry's response;
    matching by request ID gives each request its own, in any order."""
    prompt = tokenizer.encode("hello")
    path = write_trace(tmp_path / "t.jsonl", [
        {"request_id": "cmpl-a-0", "prompt_token_ids": prompt,
         "response_token_ids": [11, 12]},
        {"request_id": "cmpl-b-0", "prompt_token_ids": prompt,
         "response_token_ids": [21, 22, 23]},
    ])
    sim = Simulator(path, tokenizer)
    # B arrives before A, the reverse of trace order.
    assert [sim.next_token("cmpl-b-0", prompt, i) for i in range(3)] == \
        [21, 22, 23]
    assert [sim.next_token("cmpl-a-0", prompt, i) for i in range(2)] == \
        [11, 12]


def test_request_id_entry_rejects_wrong_prompt(tmp_path, tokenizer):
    path = write_trace(tmp_path / "t.jsonl", [
        {"request_id": "cmpl-a-0", "prompt_token_ids": tokenizer.encode("hi"),
         "response_token_ids": [11]},
    ])
    sim = Simulator(path, tokenizer)
    with pytest.raises(ValueError, match="prompt mismatch"):
        sim.next_token("cmpl-a-0", tokenizer.encode("bye"), 0)


def test_unknown_prompt_finishes_immediately(tokenizer, trace_path):
    sim = Simulator(trace_path, tokenizer)
    ids = tokenizer.encode("not in the trace")
    assert sim.next_token("x", ids, 0) == tokenizer.eos_token_id


# ------------------------------------------------------------ Engine (v0)


def test_engine_replays_trace(trace_path):
    engine = make_engine(simulator_trace=trace_path)
    outputs, _ = run_to_completion(engine,
                                   [entry["prompt"] for entry in TRACE])
    for i, entry in enumerate(TRACE):
        assert outputs[str(i)].outputs[0].text == entry["response"]
        assert outputs[str(i)].outputs[0].finish_reason == "stop"


def test_max_tokens_truncates_response(trace_path, tokenizer):
    engine = make_engine(simulator_trace=trace_path)
    outputs, _ = run_to_completion(engine, [TRACE[1]["prompt"]],
                                   SamplingParams(max_tokens=3))
    out = outputs["0"].outputs[0]
    assert out.finish_reason == "length"
    assert len(out.token_ids) == 3
    assert list(out.token_ids) == tokenizer.encode(
        TRACE[1]["response"], add_special_tokens=False)[:3]


def test_continuous_batching(tmp_path):
    """Requests added together are decoded in the same steps, so the number
    of steps is about one response length, not the sum of all of them."""
    num_requests, response_len = 8, 20
    entries = [{
        "prompt": f"Request number {i}",
        "response": " word" * response_len
    } for i in range(num_requests)]
    engine = make_engine(simulator_trace=write_trace(tmp_path / "t.jsonl",
                                                     entries))
    outputs, steps = run_to_completion(engine,
                                       [e["prompt"] for e in entries])
    assert len(outputs) == num_requests
    assert all(o.outputs[0].finish_reason == "stop"
               for o in outputs.values())
    assert steps <= response_len + 5


def test_prefix_caching_reports_cached_tokens(tmp_path):
    shared = "You are a helpful assistant. " * 20
    entries = [{
        "prompt": shared + "Question one?",
        "response": " Answer one."
    }, {
        "prompt": shared + "Question two?",
        "response": " Answer two."
    }]
    path = write_trace(tmp_path / "t.jsonl", entries)

    for enable_prefix_caching in (True, False):
        engine = make_engine(simulator_trace=path,
                             enable_prefix_caching=enable_prefix_caching)
        # Run sequentially so the second request can reuse the first's
        # blocks.
        first, _ = run_to_completion(engine, [entries[0]["prompt"]])
        engine.add_request("second", entries[1]["prompt"],
                           SamplingParams(max_tokens=64))
        second = None
        while engine.has_unfinished_requests():
            for out in engine.step():
                if out.finished:
                    second = out
        assert second.outputs[0].text == " Answer two."
        block_size = engine.cache_config.block_size
        if enable_prefix_caching:
            assert second.num_cached_tokens > 0
            assert second.num_cached_tokens % block_size == 0
            # Only the shared prefix can be a hit.
            assert second.num_cached_tokens < len(second.prompt_token_ids)
        else:
            assert not second.num_cached_tokens


def test_preemption_with_small_cache(tmp_path):
    """With a tiny KV cache the scheduler must preempt and recompute, and the
    replayed responses must still be exact."""
    entries = [{
        "prompt": f"Prompt {i}",
        "response": "".join(f" w{i}_{j}" for j in range(15))
    } for i in range(6)]
    engine = make_engine(simulator_trace=write_trace(tmp_path / "t.jsonl",
                                                     entries),
                         num_gpu_blocks_override=8,
                         max_model_len=128,
                         enable_prefix_caching=True)
    outputs, _ = run_to_completion(engine, [e["prompt"] for e in entries],
                                   SamplingParams(max_tokens=200))
    assert engine.scheduler[0].num_cumulative_preemption > 0
    for i, entry in enumerate(entries):
        assert outputs[str(i)].outputs[0].text == entry["response"]


def test_kv_cache_size_from_simulated_memory():
    engine = make_engine(simulator_kv_cache_memory_gb=1.0)
    block_bytes = CacheEngine.get_cache_block_size(engine.cache_config,
                                                   engine.model_config,
                                                   engine.parallel_config)
    assert engine.cache_config.num_gpu_blocks == GiB_bytes // block_bytes

    engine = make_engine(num_gpu_blocks_override=200)
    assert engine.cache_config.num_gpu_blocks == 200


@pytest.mark.asyncio
async def test_async_engine(trace_path):
    engine = AsyncLLMEngine.from_engine_args(
        AsyncEngineArgs(model=MODEL, simulator_trace=trace_path))
    final = None
    async for out in engine.generate(TRACE[0]["prompt"],
                                     SamplingParams(max_tokens=64), "req"):
        final = out
    assert final.finished
    assert final.outputs[0].text == TRACE[0]["response"]


# ------------------------------------------------------------ Online server


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    path = write_trace(
        tmp_path_factory.mktemp("trace") / "chat.jsonl", [{
            "messages": [{
                "role": "user",
                "content": "Hi, who are you?"
            }],
            "response": "I am a simulated assistant."
        }, {
            "prompt": "The quick brown fox",
            "response": " jumps over the lazy dog."
        }])
    port = _free_port()
    proc = subprocess.Popen([
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", CHAT_MODEL, "--simulator-trace", path,
        "--enable-prefix-caching", "--return-tokens-as-token-ids", "--host", "127.0.0.1", "--port",
        str(port)
    ])
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 300
        while True:
            try:
                if requests.get(url + "/health", timeout=2).ok:
                    break
            except requests.ConnectionError:
                pass
            assert proc.poll() is None, "server exited during startup"
            assert time.time() < deadline, "server did not start"
            time.sleep(1)
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def test_server_chat_completion(server):
    resp = requests.post(server + "/v1/chat/completions",
                         json={
                             "model": CHAT_MODEL,
                             "messages": [{
                                 "role": "user",
                                 "content": "Hi, who are you?"
                             }]
                         }).json()
    choice = resp["choices"][0]
    assert choice["message"]["content"] == "I am a simulated assistant."
    assert choice["finish_reason"] == "stop"


def test_server_completion_streaming(server):
    resp = requests.post(server + "/v1/completions",
                         json={
                             "model": CHAT_MODEL,
                             "prompt": "The quick brown fox",
                             "max_tokens": 50,
                             "stream": True, "logprobs": 0
                         },
                         stream=True)
    token_ids = []
    text = ""
    for line in resp.iter_lines():
        if line.startswith(b"data: ") and line != b"data: [DONE]":
            choice = json.loads(line[6:])["choices"][0]
            text += choice["text"]
            token_ids.extend(int(t.removeprefix("token_id:"))
                             for t in choice["logprobs"]["tokens"])
    assert text == " jumps over the lazy dog."
    tokenizer = get_tokenizer(CHAT_MODEL)
    assert token_ids == (
        tokenizer.encode(text, add_special_tokens=False)
        + [tokenizer.eos_token_id]
    )

@pytest.mark.parametrize("suffix, skipped", [([102], 32), ([], 32)])
def test_online_replay_reports_exact_shared_prefix(tmp_path, suffix, skipped):
    import asyncio

    from milestone2.analyze import measure
    from milestone2.run import run_case

    shared = [100] * 32
    turns = [
        {"request_id": "m2-first", "prompt_token_ids": shared + [101],
         "response_token_ids": [110]},
        {"request_id": "m2-second", "prompt_token_ids": shared + suffix,
         "response_token_ids": [111]},
    ]
    for turn in turns:
        turn["arrival_s"] = 0
    trace = {
        "model": MODEL, "context": 128,
        "conversations": [{"source_index": 0, "source_id": "shared-prefix",
                           "turns": turns}],
    }
    path = tmp_path / "online-prefix"
    asyncio.run(run_case(path, trace, "multi", 0.0625, 16, "LRU"))
    requests = json.loads((path / "requests.json").read_text())
    events = [json.loads(line) for line in
              (path / "cache.jsonl").read_text().splitlines()]
    rows, blocks, _, evictions = measure(requests, events)
    assert [row["cached_tokens"] for row in rows] == [0, skipped]
    assert rows[1]["hit_fraction"] == skipped / (32 + len(suffix))
    assert evictions == 0
    assert sorted(block["hits"] for block in blocks) == [1, 1]
    prefills = [event for event in events if event["event"] == "prefill"]
    admissions = [(event["block_id"], event["block_hash"])
                  for event in events if event["event"] == "admit"
                  and event["time_s"] <= prefills[0]["time_s"]]
    assert [tuple(hit) for hit in prefills[1]["hits"]] == admissions
