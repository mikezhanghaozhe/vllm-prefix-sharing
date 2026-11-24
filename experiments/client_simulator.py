#!/usr/bin/env python3
"""Client simulator (Milestone 2, Task 1).

Replays a workload built by build_sharegpt_trace.py against a running vLLM
(simulator) OpenAI-compatible server.

Timing
  * ShareGPT has no timestamps, so conversations arrive as a Poisson process:
    inter-arrival gaps are Exponential(1/rate).
  * Within a conversation, turn k+1 can only be sent after turn k's response
    has been received (its prompt contains that response), plus an
    Exponential(think_mean) "user thinking / typing" delay.
  * If a workload entry carries "arrival_time" (seconds) for turn 0, that value
    is used instead of the Poisson draw (for traces that have timestamps).
  * M3 per-request timing (written by the M3 workload builders):
      "delay"         wait exactly this long after the previous response
                      (CC-Bench: the session's real tool / user time)
      "think_mean"    wait Exponential(think_mean) instead of the global
                      think time (AgentBank: environment latency)
      "arrival_time"  on a later turn: also not before this absolute time
                      (Bailian: real timestamps)
    time_scale divides all of these, like the global rate / think time.

Prompts
  The workload already contains chat-template-formatted token ids (see
  build_sharegpt_trace.py), so the client sends them to /v1/completions as a
  token id list: the server sees exactly the tokens a chat front-end would.

Per-request results (JSONL): conv_id, turn, t_send (epoch seconds), ttft,
e2e, prompt_len, expected_out, completion_tokens, status, error.
"""
import argparse
import asyncio
import json
import random
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

import aiohttp


def load_workload(path: str) -> Dict[int, List[Dict[str, Any]]]:
    convs: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    # json creates a new int object per token; share one object per token
    # id so long agent / coding workloads fit in memory.
    intern: Dict[int, int] = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                for key in ("prompt_token_ids", "response_token_ids"):
                    if key in r:
                        r[key] = [intern.setdefault(t, t) for t in r[key]]
                convs[r["conv_id"]].append(r)
    for turns in convs.values():
        turns.sort(key=lambda r: r["turn"])
    return dict(convs)


def arrival_times(conv_ids: List[int], rate: float, rng: random.Random,
                  convs: Dict[int, List[Dict[str, Any]]],
                  time_scale: float = 1.0) -> Dict[int, float]:
    """Poisson process over conversations (or the trace's own timestamps)."""
    times: Dict[int, float] = {}
    t = 0.0
    for cid in conv_ids:
        t += rng.expovariate(rate)
        at = convs[cid][0].get("arrival_time")
        times[cid] = t if at is None else at / time_scale
    return times


async def send_request(session: aiohttp.ClientSession, url: str, model: str,
                       req: Dict[str, Any], t0: float) -> Dict[str, Any]:
    expected = len(req["response_token_ids"])
    body = {
        "model": model,
        "prompt": req["prompt_token_ids"],
        # Slack so the simulator can emit EOS and the request finishes with
        # finish_reason="stop" like a real one.
        "max_tokens": expected + 8,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    rec: Dict[str, Any] = {
        "conv_id": req["conv_id"], "turn": req["turn"],
        "workload": req.get("workload"),
        "t_send": time.time(), "prompt_len": len(req["prompt_token_ids"]),
        "expected_out": expected, "ttft": None, "e2e": None,
        "completion_tokens": None, "status": None, "error": None,
    }
    start = time.perf_counter()
    try:
        async with session.post(url + "/v1/completions", json=body) as resp:
            rec["status"] = resp.status
            if resp.status != 200:
                rec["error"] = (await resp.text())[:300]
            else:
                async for raw in resp.content:
                    line = raw.decode().strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if chunk.get("choices") and rec["ttft"] is None:
                        rec["ttft"] = time.perf_counter() - start
                    if chunk.get("usage"):
                        rec["completion_tokens"] = chunk["usage"].get(
                            "completion_tokens")
    except Exception as e:  # connection errors, timeouts, ...
        rec["error"] = repr(e)
    rec["e2e"] = time.perf_counter() - start
    return rec


def gap_before(req: Dict[str, Any], think_mean: float, rng: random.Random,
               time_scale: float = 1.0) -> float:
    """Seconds to wait between the previous turn's response and `req`.
    think_mean is the global think time, already divided by time_scale."""
    if "delay" in req:
        return max(0.0, float(req["delay"])) / time_scale
    mean = (float(req["think_mean"]) / time_scale
            if "think_mean" in req else think_mean)
    return rng.expovariate(1.0 / mean) if mean > 0 else 0.0


async def run_conversation(session, url, model, turns, start_at: float,
                           think_mean: float, rng: random.Random, t0: float,
                           results: List[Dict[str, Any]],
                           time_scale: float = 1.0) -> None:
    await asyncio.sleep(max(0.0, t0 + start_at - time.perf_counter()))
    for i, req in enumerate(turns):
        if i:
            wait = gap_before(req, think_mean, rng, time_scale)
            if "arrival_time" in req:  # not before the trace's own time
                wait = max(wait, t0 + req["arrival_time"] / time_scale -
                           time.perf_counter())
            if wait > 0:
                await asyncio.sleep(wait)
        rec = await send_request(session, url, model, req, t0)
        results.append(rec)
        if rec["status"] != 200:
            return  # the next turn's context would be wrong; stop here


async def replay(url: str, model: str, workload: str, rate: float,
                 think_mean: float, seed: int, max_conversations: Optional[int],
                 time_scale: float = 1.0) -> List[Dict[str, Any]]:
    """rate and think_mean are used as given (callers scale them);
    time_scale divides the per-request times stored in the workload."""
    rng = random.Random(seed)
    convs = load_workload(workload)
    conv_ids = sorted(convs)[:max_conversations]
    starts = arrival_times(conv_ids, rate, rng, convs, time_scale)
    results: List[Dict[str, Any]] = []
    connector = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=None)
    t0 = time.perf_counter()
    async with aiohttp.ClientSession(connector=connector,
                                     timeout=timeout) as session:
        await asyncio.gather(*[
            run_conversation(session, url, model, convs[cid], starts[cid],
                             think_mean, random.Random(rng.random()), t0,
                             results, time_scale) for cid in conv_ids
        ])
    return results


def summarize(results: List[Dict[str, Any]]) -> str:
    ok = [r for r in results if r["status"] == 200]
    if not ok:
        return "no successful requests"
    ttft = sorted(r["ttft"] for r in ok if r["ttft"] is not None)
    p = lambda q: ttft[min(len(ttft) - 1, int(q * len(ttft)))]
    return (f"{len(ok)}/{len(results)} ok, TTFT p50 {p(.5) * 1e3:.0f} ms, "
            f"p99 {p(.99) * 1e3:.0f} ms")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True,
                    help="model name exactly as the server was started with")
    ap.add_argument("--workload", required=True)
    ap.add_argument("--out", required=True, help="per-request results JSONL")
    ap.add_argument("--rate", type=float, default=2.0,
                    help="conversation arrival rate (per second)")
    ap.add_argument("--think-mean", type=float, default=10.0,
                    help="mean think time between turns (seconds)")
    ap.add_argument("--max-conversations", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    results = asyncio.run(
        replay(args.url, args.model, args.workload, args.rate,
               args.think_mean, args.seed, args.max_conversations))
    results.sort(key=lambda r: r["t_send"])
    with open(args.out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(summarize(results))


if __name__ == "__main__":
    main()
