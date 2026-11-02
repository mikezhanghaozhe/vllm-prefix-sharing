"""Replay prepared ShareGPT conversations against the vLLM simulator.

Backwards-compatible with the existing Milestone 2 replay client, plus:
    --server http://127.0.0.1:8000
    --output /path/to/per-run-client.jsonl
    --seed 42

For use in VS Code: replace milestone2/replay_client.py with this file.
"""

import argparse
import asyncio
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import aiohttp


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
BASE_DIR = Path(__file__).resolve().parent


def load_requests(path: Path) -> dict:
    conversations = defaultdict(list)
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                request = json.loads(line)
                conversations[request["conversation_id"]].append(request)
    return conversations


async def send_request(client, server, request, start_time, semaphore):
    payload = {
        "model": MODEL,
        "prompt": request["prompt_token_ids"],
        "add_special_tokens": False,
        "max_tokens": len(request["response_token_ids"]) + 1,
        "temperature": 0,
    }

    async with semaphore:
        sent_at = time.perf_counter()
        async with client.post(f"{server}/v1/completions", json=payload) as response:
            result = await response.json(content_type=None)
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {result}")
        latency = time.perf_counter() - sent_at

    return {
        "conversation_id": request["conversation_id"],
        "turn_index": request["turn_index"],
        "server_request_id": result["id"] + "-0",
        "send_offset_s": sent_at - start_time,
        "latency_s": latency,
        "prompt_tokens": len(request["prompt_token_ids"]),
        "response_matches": (
            result["choices"][0]["text"] == request["response_text"]
        ),
    }


async def replay_conversation(client, server, turns, start_time, semaphore,
                              results, rng, mean_think_time):
    # A user's turn N+1 is only submitted after receiving turn N's response.
    for index, request in enumerate(turns):
        if index > 0 and mean_think_time > 0:
            await asyncio.sleep(rng.expovariate(1.0 / mean_think_time))
        result = await send_request(client, server, request, start_time, semaphore)
        results.append(result)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["single", "multi"], default="multi")
    parser.add_argument("--arrival-rate", type=float, default=2.0,
                        help="Average new conversations per second")
    parser.add_argument("--mean-think-time", type=float, default=0.5,
                        help="Average seconds before each follow-up turn")
    parser.add_argument("--server", default="http://127.0.0.1:8000",
                        help="Simulated vLLM API base URL")
    parser.add_argument("--output", type=Path, default=None,
                        help="Client JSONL destination (default: results/MODE_client.jsonl)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.arrival_rate <= 0 or args.mean_think_time < 0:
        parser.error("Arrival rate must be positive and think time nonnegative")

    trace_path = BASE_DIR / "data" / "prepared" / f"{args.mode}_turn.jsonl"
    results_path = (args.output if args.output is not None else
                    BASE_DIR / "results" / f"{args.mode}_client.jsonl")
    conversations = load_requests(trace_path)
    if not conversations:
        raise ValueError(f"No requests found in {trace_path}")

    arrival_rng = random.Random(args.seed)
    semaphore = asyncio.Semaphore(8)
    results = []
    start_time = time.perf_counter()

    timeout = aiohttp.ClientTimeout(total=300)
    server = args.server.rstrip("/")
    async with aiohttp.ClientSession(timeout=timeout) as client:
        tasks = []
        for index, turns in enumerate(conversations.values()):
            await asyncio.sleep(arrival_rng.expovariate(args.arrival_rate))
            tasks.append(asyncio.create_task(replay_conversation(
                client, server, turns, start_time, semaphore, results,
                random.Random(args.seed + index + 1), args.mean_think_time,
            )))
        await asyncio.gather(*tasks)

    duration = time.perf_counter() - start_time
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    matched = sum(r["response_matches"] for r in results)
    print("Mode:", args.mode)
    print("Conversations:", len(conversations))
    print("Completed requests:", len(results))
    print("Responses matching trace:", matched)
    print(f"Total duration: {duration:.2f} seconds")
    print(f"Results saved to: {results_path}")


if __name__ == "__main__":
    asyncio.run(main())
