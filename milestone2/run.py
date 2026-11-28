"""Run paired ShareGPT replays and one-variable-at-a-time cache sweeps."""

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import httpx

# Simulated KV cache memory (GiB) for the size sweep, run with every policy.
# Every size must hold one --context-length request (0.125 GiB = 10,912 tokens).
CACHE_SIZES_GIB = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
# Block sizes are compared at a size where blocks get evicted.
BLOCK_SWEEP_GIB = 0.25
POLICIES = ["LRU", "FIFO", "LFU"]


async def replay(client, model, conversations, workload):
    loop = asyncio.get_running_loop()
    start = loop.time()

    async def conversation(record):
        turns = record["turns"][:1] if workload == "single" else record["turns"]
        completed = []
        for index, turn in enumerate(turns):
            # A follow-up waits think_s after the previous answer; a turn with
            # a trace time (arrival_s) is also not sent before that time.
            if "think_s" in turn:
                await asyncio.sleep(turn["think_s"])
            if "arrival_s" in turn:
                await asyncio.sleep(max(0, start + turn["arrival_s"] - loop.time()))
            request_id = turn["request_id"]
            sent_s = loop.time() - start
            expected = turn["response_token_ids"]
            completion_tokens = None
            done = False
            finish_reason = None
            async with client.stream(
                "POST", "/v1/completions", headers={"X-Request-Id": request_id},
                json={"model": model, "prompt": turn["prompt_token_ids"],
                      "max_tokens": len(expected),
                      "stream": True, "stream_options": {"include_usage": True}},
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    if line == "data: [DONE]":
                        done = True
                        break
                    chunk = json.loads(line[6:])
                    if "error" in chunk:
                        raise RuntimeError(chunk["error"])
                    if chunk.get("usage"):
                        completion_tokens = chunk["usage"]["completion_tokens"]
                    for choice in chunk["choices"]:
                        finish_reason = choice["finish_reason"] or finish_reason
            if not done or finish_reason != "length" or completion_tokens != len(expected):
                raise RuntimeError(f"Incomplete or incorrect replay for {request_id}")
            finished = loop.time()
            completed.append({
                "request_id": f"cmpl-{request_id}-0",
                "source_index": record["source_index"],
                "source_id": record["source_id"], "turn": index,
                "workload": workload, "sent_s": sent_s,
                "finished_s": finished - start,
                # time.monotonic(), the clock of the server's cache.jsonl
                "finished_monotonic": finished,
                "response_tokens": completion_tokens,
            })
        return completed

    tasks = [asyncio.create_task(conversation(row)) for row in conversations]
    try:
        rows = await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return [row for group in rows for row in group]


async def wait_until_ready(client, server):
    deadline = asyncio.get_running_loop().time() + 300
    while asyncio.get_running_loop().time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"Server exited with status {server.returncode}")
        try:
            if (await client.get("/health", timeout=2)).is_success:
                return
        except httpx.TransportError:
            pass
        await asyncio.sleep(0.5)
    raise TimeoutError("Server startup exceeded five minutes")


async def run_case(path, trace, workload, memory, block_size, policy, *, num_blocks=None,
                   server_args=(), timeout=120.0):
    """Start a simulator server for one case, replay the trace and stop it.

    server_args: extra vLLM arguments (e.g. the simulated step times).
    timeout: per-request HTTP timeout in seconds, None for no limit.
    """
    extra_args = list(server_args)
    path.mkdir(parents=True)
    trace_path = path / "trace.jsonl"
    with trace_path.open("w", encoding="utf-8") as handle:
        for conv in trace["conversations"]:
            turns = conv["turns"][:1] if workload == "single" else conv["turns"]
            for turn in turns:
                # Match each request by the ID vLLM gives it (X-Request-Id
                # "m2-1-0" becomes "cmpl-m2-1-0-0"), so identical prompts
                # with different responses can't swap responses.
                entry = dict(turn, request_id=f"cmpl-{turn['request_id']}-0")
                handle.write(json.dumps(entry) + "\n")

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, VLLM_FORCE_SIMULATOR="1",
               VLLM_PREFIX_EXPERIMENT_LOG=str((path / "cache.jsonl").resolve()),
               VLLM_PREFIX_EVICTION_POLICY=policy, VLLM_NO_USAGE_STATS="1")
    server_args = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--host", "127.0.0.1", "--port", str(port),
        "--model", trace["model"], "--max-model-len", str(trace["context"]),
        "--simulator-trace", str(trace_path.resolve()),
        "--simulator-kv-cache-memory-gb", str(memory), "--block-size", str(block_size),
        "--enable-prefix-caching",
    ]
    if num_blocks is not None:
        server_args.extend(["--num-gpu-blocks-override", str(num_blocks)])
    server_args.extend(extra_args)
    (path / "config.json").write_text(json.dumps(
        {**{key: value for key, value in trace.items() if key != "conversations"},
         "workload": workload, "memory_gib": memory, "block_size": block_size,
         "policy": policy, **({"num_gpu_blocks": num_blocks} if num_blocks is not None else {}),
         **({"server_args": extra_args} if extra_args else {})}, indent=2), encoding="utf-8")
    with (path / "server.log").open("w", encoding="utf-8") as log:
        server = subprocess.Popen(server_args, env=env, stdout=log,
                                  stderr=subprocess.STDOUT)
        try:
            url = f"http://127.0.0.1:{port}"
            limits = httpx.Limits(max_connections=None, max_keepalive_connections=20)
            async with httpx.AsyncClient(base_url=url, timeout=timeout, limits=limits,
                                         trust_env=False) as client:
                await wait_until_ready(client, server)
                rows = await replay(client, trace["model"], trace["conversations"],
                                    workload)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
    (path / "requests.json").write_text(json.dumps(rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=1,
                        help="Number of cases to run at the same time")
    args = parser.parse_args()
    trace = json.loads(args.trace.read_text(encoding="utf-8"))
    cases = [("baseline", 8.0, 16, "LRU")]
    if not args.baseline_only:
        # "baseline" is the 8 GiB / LRU point of the size sweep.
        cases += [(f"mem{memory}_{policy.lower()}", memory, 16, policy)
                  for memory in CACHE_SIZES_GIB for policy in POLICIES
                  if (memory, policy) != (8.0, "LRU")]
        cases += [(f"block_{size}", BLOCK_SWEEP_GIB, size, "LRU") for size in (8, 32)]

    async def run():
        # Each case has its own server, port and output folder, so cases can overlap.
        slots = asyncio.Semaphore(args.jobs)

        async def one(name, memory, block_size, policy, workload):
            async with slots:
                path = args.output / f"{name}_{workload}"
                print(f"Running {path}", flush=True)
                await run_case(path, trace, workload, memory, block_size, policy)

        await asyncio.gather(*(one(*case, workload) for case in cases
                               for workload in ("single", "multi")))

    asyncio.run(run())


if __name__ == "__main__":
    main()
