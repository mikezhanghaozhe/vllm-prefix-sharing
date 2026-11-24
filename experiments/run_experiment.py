#!/usr/bin/env python3
"""Run ONE experiment: start the simulator server, replay a workload, stop the
server, and analyze the statistics it wrote.

    python experiments/run_experiment.py \
        --workload data/sharegpt_multi.jsonl --out results/multi_default

Cache parameters (Task 3):
    --cache-tokens N     KV cache capacity in tokens (blocks = N // block_size,
                         so the capacity stays fixed when the block size varies);
                         default: the simulator's own size (--kv-cache-gb, 8 GiB)
    --block-size B       tokens per block (vLLM v0 accepts 8, 16, 32, 64, 128)
    --eviction-policy P  lru | lfu | fifo | ward[:options] (M3)
    --no-prefix-caching  baseline without prefix caching

--time-scale S runs the experiment S times faster: simulated step latencies and
think times are divided by S and arrival rates multiplied by S, and the
analysis multiplies measured times back by S. Python overhead per engine step
is not scaled, so keep S small (<= 5) and compare against S=1 once.
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_run  # noqa: E402
import client_simulator  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def server_cmd(args, port: int, stats_path: str) -> List[str]:
    s = args.time_scale
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", args.model,
        "--simulator-trace", args.workload,
        "--simulator-stats-path", stats_path,
        "--simulator-eviction-policy", args.eviction_policy,
        "--simulator-step-time", str(args.step_time / s),
        "--simulator-prefill-time-per-token", str(args.prefill_time / s),
        "--simulator-decode-time-per-seq", str(args.decode_time / s),
        "--block-size", str(args.block_size),
        "--max-model-len", str(args.max_model_len),
        "--host", "127.0.0.1", "--port", str(port),
        "--disable-log-requests",
    ]
    if args.prefix_caching:
        cmd.append("--enable-prefix-caching")
    if args.cache_tokens:
        blocks = max(1, args.cache_tokens // args.block_size)
        cmd += ["--num-gpu-blocks-override", str(blocks)]
    else:
        cmd += ["--simulator-kv-cache-memory-gb", str(args.kv_cache_gb)]
    return cmd


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--workload", required=True)
    ap.add_argument("--out", required=True, help="result directory")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--max-model-len", type=int, default=8192)
    # cache parameters
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--cache-tokens", type=int, default=None)
    ap.add_argument("--kv-cache-gb", type=float, default=8.0)
    ap.add_argument("--eviction-policy", default="lru",
                    help="lru | lfu | fifo | ward[:options], see "
                    "vllm/core/sim_evictors.py")
    ap.add_argument("--no-prefix-caching", dest="prefix_caching",
                    action="store_false")
    # simulated hardware speed (seconds)
    ap.add_argument("--step-time", type=float, default=0.008)
    ap.add_argument("--prefill-time", type=float, default=5e-5,
                    help="per uncached prefill token")
    ap.add_argument("--decode-time", type=float, default=1e-4,
                    help="per decoding sequence per step")
    # client
    ap.add_argument("--rate", type=float, default=2.0,
                    help="conversation arrivals per second")
    ap.add_argument("--think-mean", type=float, default=10.0)
    ap.add_argument("--max-conversations", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    stats_path = os.path.join(args.out, "stats.jsonl")
    cfg = dict(vars(args))
    cfg["workload_name"] = os.path.basename(args.workload)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    port = args.port or free_port()
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")
    log = open(os.path.join(args.out, "server.log"), "w")
    proc = subprocess.Popen(server_cmd(args, port, stats_path), stdout=log,
                            stderr=subprocess.STDOUT, env=env)
    try:
        deadline = time.time() + 600
        while not healthy(url):
            if proc.poll() is not None:
                log.flush()
                tail = open(os.path.join(args.out, "server.log")).read()[-3000:]
                sys.exit(f"server exited during startup:\n{tail}")
            if time.time() > deadline:
                sys.exit("server did not become healthy in 10 minutes")
            time.sleep(1)

        s = args.time_scale
        results = __import__("asyncio").run(
            client_simulator.replay(url, args.model, args.workload,
                                    args.rate * s, args.think_mean / s,
                                    args.seed, args.max_conversations,
                                    time_scale=s))
        results.sort(key=lambda r: r["t_send"])
        with open(os.path.join(args.out, "client.jsonl"), "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
        print(client_simulator.summarize(results))
        time.sleep(2.5)  # let the tracker flush its last events
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()

    summary = analyze_run.summarize_run(args.out)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items()
                      if not isinstance(v, (dict, list))}, indent=2))


if __name__ == "__main__":
    main()
