"""Milestone 2 Task 3: automated cache-parameter experiments.

Place this file in milestone2/run_cache_sweep.py. Requires the updated
milestone2/replay_client.py with --server and --output support.

Run from your repository root, with your previous vLLM server STOPPED:

    python milestone2/run_cache_sweep.py --dry-run
    python milestone2/run_cache_sweep.py --cache-gb 0.1 --block-sizes 16
    python milestone2/run_cache_sweep.py

Default: 9 multi-turn LRU experiments. After running
enable_eviction_policies.py --apply, use --policies fifo lfu to compare the
other policies on exactly the same workload.

The script starts one isolated server per configuration, waits for /health,
replays the same prepared ShareGPT trace, checks exact trace matching, saves
per-run client/server/block logs, and stops only the server it started.
All outputs live under a new timestamped results/sweeps/ directory.
"""

import argparse
import csv
import json
import math
import os
import secrets
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


MILESTONE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MILESTONE_DIR.parent
DEFAULT_OUTPUT_ROOT = MILESTONE_DIR / "results" / "sweeps"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Expected output file not found: {path}")
    rows = []
    with path.open(encoding="utf-8") as file:
        for lineno, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path}:{lineno}") from error
    return rows


def percentile(numbers: list[float], fraction: float) -> float:
    values = sorted(numbers)
    if not values:
        return math.nan
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * fraction
    lo = int(position)
    weight = position - lo
    return values[lo] * (1 - weight) + values[min(lo + 1, len(values) - 1)] * weight


def require_free_port(port: int) -> None:
    # A healthy *other* vLLM server is not our server. Never send experiments
    # to it and never terminate a process the script did not start.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        # uvicorn enables SO_REUSEADDR. Without matching that setting,
        # recently closed TCP connections in TIME_WAIT can incorrectly make
        # a stopped server appear to be still listening.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as error:
            raise RuntimeError(
                f"Port {port} is already in use. Stop the existing server "
                "with Ctrl+C before running the sweep."
            ) from error


def wait_for_free_port(port: int, timeout_s: float = 30.0) -> None:
    """Allow our previous server time to fully release its listener."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            require_free_port(port)
            return
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Port {port} is still occupied after {timeout_s:g}s. "
                    "A previous server may still be running. "
                    "Check the existing server terminal before retrying."
                )
            time.sleep(0.5)


def wait_for_health(process: subprocess.Popen, port: int, timeout_s: float) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        exit_code = process.poll()
        if exit_code is not None:
            raise RuntimeError(
                f"Simulator server exited before it became healthy (code {exit_code})."
            )
        try:
            with urllib.request.urlopen(url, timeout=1.5) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError, TimeoutError):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Simulator did not become healthy within {timeout_s:g}s")


def stop_owned_server(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    # start_new_session=True creates a dedicated process group. Never signal
    # unrelated services or select processes by name.
    for sig, seconds in ((signal.SIGINT, 12), (signal.SIGTERM, 6),
                         (signal.SIGKILL, 3)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=seconds)
            return
        except subprocess.TimeoutExpired:
            continue


def write_json(path: Path, record: dict) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")


def summarize_run(run_dir: Path, config: dict, expected_requests: int) -> dict:
    clients = read_jsonl(run_dir / "client.jsonl")
    servers = read_jsonl(run_dir / "server.jsonl")
    blocks_path = run_dir / "blocks.jsonl"
    blocks = read_jsonl(blocks_path) if blocks_path.exists() else []

    if len(clients) != expected_requests:
        raise ValueError(
            f"Expected {expected_requests} requests, got {len(clients)}"
        )
    if not all(c["response_matches"] for c in clients):
        raise ValueError("One or more simulated responses differ from the trace")

    # Per-request accounting is joined by ID, not by asynchronous completion order.
    server_by_id = {}
    for server in servers:
        if server["request_id"] in server_by_id:
            raise ValueError(f"Duplicate server request: {server['request_id']}")
        server_by_id[server["request_id"]] = server
    if len(server_by_id) != len(clients):
        raise ValueError("Request metrics do not match client request count")

    prompt_tokens = 0
    cached_tokens = 0
    for client in clients:
        request_id = client["server_request_id"]
        if request_id not in server_by_id:
            raise ValueError(f"Missing server metrics for {request_id}")
        server = server_by_id[request_id]
        if int(client["prompt_tokens"]) != int(server["prompt_tokens"]):
            raise ValueError(f"Prompt-token mismatch for {request_id}")
        prompt_tokens += int(server["prompt_tokens"])
        cached_tokens += int(server["cached_tokens"])

    latencies = [float(c["latency_s"]) for c in clients]
    expected_block_hits = sum(int(s["cached_tokens"]) for s in servers)
    observed_block_tokens = sum(int(b["block_size"]) for b in blocks)
    if observed_block_tokens != expected_block_hits:
        raise ValueError(
            f"Block log covers {observed_block_tokens} cached tokens, "
            f"but request log reports {expected_block_hits}. "
            "Check that both logging variables were set for this run."
        )

    return {
        "mode": config["mode"],
        "eviction_policy": config["policy"],
        "kv_cache_gb": config["cache_gb"],
        "block_size": config["block_size"],
        "requests": len(clients),
        "matching_responses": sum(c["response_matches"] for c in clients),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "token_weighted_cached_pct": (100 * cached_tokens / prompt_tokens
                                      if prompt_tokens else 0.0),
        "mean_latency_s": statistics.mean(latencies),
        "p95_latency_s": percentile(latencies, 0.95),
        "cache_block_hits": len(blocks),
        "distinct_reused_prefix_blocks": len({b["block_key"] for b in blocks}),
        "run_directory": str(run_dir),
    }


def append_summary(path: Path, summary: dict) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary))
        if not exists:
            writer.writeheader()
        writer.writerow(summary)


def tail(path: Path, num_lines: int = 35) -> str:
    if not path.exists():
        return "(server log missing)"
    # Read only our own per-configuration server output for diagnostics.
    with path.open(encoding="utf-8", errors="replace") as file:
        return "".join(file.readlines()[-num_lines:])


def run_one(config: dict, parent_dir: Path, args, expected_requests: int) -> dict:
    wait_for_free_port(args.port)
    label = (f"{config['policy']}_{config['mode']}_"
             f"mem{config['cache_gb']:g}_block{config['block_size']}")
    run_dir = parent_dir / label
    # A failed prior attempt is left untouched; a retry gets a new directory.
    attempt = 2
    while run_dir.exists():
        run_dir = parent_dir / f"{label}_retry{attempt}"
        attempt += 1
    run_dir.mkdir(parents=True, exist_ok=False)

    trace = MILESTONE_DIR / "data" / "prepared" / f"{config['mode']}_turn.jsonl"
    server_cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", args.model,
        "--simulator-trace", str(trace),
        "--enable-prefix-caching",
        "--block-size", str(config["block_size"]),
        "--simulator-kv-cache-memory-gb", str(config["cache_gb"]),
        "--max-model-len", str(args.max_model_len),
        "--port", str(args.port),
    ]
    client_cmd = [
        sys.executable, str(MILESTONE_DIR / "replay_client.py"),
        "--mode", config["mode"],
        "--server", f"http://127.0.0.1:{args.port}",
        "--output", str(run_dir / "client.jsonl"),
        "--seed", str(args.seed),
        "--arrival-rate", str(args.arrival_rate),
        "--mean-think-time", str(args.mean_think_time),
    ]
    server_env = os.environ.copy()
    server_env["VLLM_SIMULATOR"] = "1"
    server_env["VLLM_M2_EVICTION_POLICY"] = config["policy"]
    server_env["VLLM_M2_METRICS_PATH"] = str(run_dir / "server.jsonl")
    server_env["VLLM_M2_BLOCK_METRICS_PATH"] = str(run_dir / "blocks.jsonl")

    metadata = {
        **config,
        "model": args.model,
        "seed": args.seed,
        "arrival_rate": args.arrival_rate,
        "mean_think_time": args.mean_think_time,
        "max_model_len": args.max_model_len,
        "server_command": shlex.join(server_cmd),
        "client_command": shlex.join(client_cmd),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
    }
    metadata_path = run_dir / "metadata.json"
    write_json(metadata_path, metadata)

    server_log_path = run_dir / "server.log"
    with server_log_path.open("w", encoding="utf-8") as server_log:
        server = subprocess.Popen(
            server_cmd,
            cwd=PROJECT_ROOT,
            stdout=server_log,
            stderr=subprocess.STDOUT,
            env=server_env,
            start_new_session=True,
        )
        try:
            wait_for_health(server, args.port, args.startup_timeout)
            completed = subprocess.run(
                client_cmd,
                cwd=PROJECT_ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=args.client_timeout,
                check=False,
            )
            (run_dir / "client.log").write_text(completed.stdout, encoding="utf-8")
            if completed.returncode != 0:
                raise RuntimeError(
                    f"Replay client failed (exit {completed.returncode}):\n"
                    + completed.stdout[-3500:]
                )
            summary = summarize_run(run_dir, config, expected_requests)
            metadata["status"] = "succeeded"
            metadata["summary"] = summary
            return summary
        except Exception as error:
            metadata["status"] = "failed"
            metadata["error"] = str(error)
            raise RuntimeError(
                f"{label} failed: {error}\n\nServer log tail:\n"
                + tail(server_log_path)
                + f"\nFull logs: {run_dir}"
            ) from error
        finally:
            stop_owned_server(server)
            metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(metadata_path, metadata)


def create_graphs(summaries: list[dict], output_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("Install matplotlib for graphs: uv pip install matplotlib")
        return

    groups = sorted({
        (str(row["eviction_policy"]), int(row["block_size"]))
        for row in summaries
    })
    specs = [
        ("token_weighted_cached_pct", "Cached prompt tokens (%)",
         "Cache reuse vs KV-cache capacity", "reuse_vs_capacity.png"),
        ("mean_latency_s", "Mean client-observed request latency (s)",
         "Request latency vs KV-cache capacity", "latency_vs_capacity.png"),
    ]
    for column, ylabel, title, filename in specs:
        fig, ax = plt.subplots(figsize=(8, 5))
        for policy, block_size in groups:
            values = sorted(
                (row for row in summaries
                 if row["eviction_policy"] == policy
                 and int(row["block_size"]) == block_size),
                key=lambda row: float(row["kv_cache_gb"]),
            )
            ax.plot(
                [float(row["kv_cache_gb"]) for row in values],
                [float(row[column]) for row in values],
                marker="o",
                linewidth=2,
                label=f"{policy.upper()}, block {block_size}",
            )
        ax.set(xlabel="Simulated KV-cache memory (GiB)", ylabel=ylabel,
               title=title)
        if column == "token_weighted_cached_pct":
            ax.set_ylim(0, 100)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=180)
        plt.close(fig)


def read_completed_runs(summary_path: Path, mode: str,
                        policies: set[str]) -> list[dict]:
    if not summary_path.exists():
        return []
    with summary_path.open(newline="", encoding="utf-8") as file:
        summaries = list(csv.DictReader(file))
    for row in summaries:
        if row["mode"] != mode or row["eviction_policy"] not in policies:
            raise ValueError(
                "The resumed sweep contains results for a different workload "
                "or eviction policy."
            )
        metadata_path = Path(row["run_directory"]) / "metadata.json"
        if not metadata_path.is_file():
            raise ValueError(f"Missing metadata for completed run: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("status") != "succeeded":
            raise ValueError(f"Completed run is not marked successful: {metadata_path}")
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["multi", "single"], default="multi")
    parser.add_argument("--cache-gb", nargs="+", type=float,
                        default=[0.05, 0.1, 0.2])
    parser.add_argument("--block-sizes", nargs="+", type=int,
                        default=[8, 16, 32])
    parser.add_argument("--policies", nargs="+",
                        choices=["lru", "fifo", "lfu"], default=["lru"],
                        help="Eviction policies to compare (default: lru)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arrival-rate", type=float, default=2.0)
    parser.add_argument("--mean-think-time", type=float, default=0.5)
    parser.add_argument("--startup-timeout", type=float, default=300)
    parser.add_argument("--client-timeout", type=float, default=360)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--resume", type=Path, default=None,
                        help="Continue an existing sweep directory, skipping successful runs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if any(x <= 0 for x in args.cache_gb):
        parser.error("--cache-gb values must be positive")
    if any(x not in (8, 16, 32) for x in args.block_sizes):
        parser.error("Use block sizes 8, 16, or 32")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.arrival_rate <= 0 or args.mean_think_time < 0:
        parser.error("Invalid arrival rate or think time")
    if args.startup_timeout <= 0 or args.client_timeout <= 0:
        parser.error("Timeouts must be positive")
    policies = list(dict.fromkeys(args.policies))
    if any(policy != "lru" for policy in policies):
        evictor_path = PROJECT_ROOT / "vllm" / "core" / "evictor.py"
        if not evictor_path.is_file() or "M2_EVICTION_POLICIES" not in (
            evictor_path.read_text(encoding="utf-8")
        ):
            parser.error(
                "FIFO/LFU are not installed. Run:\n"
                "  python milestone2/enable_eviction_policies.py --check\n"
                "  python milestone2/enable_eviction_policies.py --apply"
            )

    trace = MILESTONE_DIR / "data" / "prepared" / f"{args.mode}_turn.jsonl"
    replay_client = MILESTONE_DIR / "replay_client.py"
    if not trace.is_file() or not replay_client.is_file():
        parser.error(f"Missing prepared trace or replay client: {trace}, {replay_client}")
    if "--output" not in replay_client.read_text(encoding="utf-8"):
        parser.error(
            "Replace milestone2/replay_client.py with the updated downloadable "
            "version that supports --output and --server."
        )

    expected_requests = sum(bool(line.strip()) for line in
                            trace.read_text(encoding="utf-8").splitlines())
    matrix = [
        {"mode": args.mode, "policy": policy,
         "cache_gb": cache_gb, "block_size": block_size}
        for policy in policies
        for cache_gb in dict.fromkeys(args.cache_gb)
        for block_size in dict.fromkeys(args.block_sizes)
    ]
    print(f"Eviction policies: {', '.join(p.upper() for p in policies)}")
    print(f"Mode: {args.mode}, requests per run: {expected_requests}")
    print(f"Configurations: {len(matrix)}")
    for index, config in enumerate(matrix, 1):
        print(f"  {index}. {config['policy'].upper()}, "
              f"cache={config['cache_gb']:g} GiB, "
              f"block_size={config['block_size']}")
    if args.dry_run:
        print("\nDry run only: no server started and no results changed.")
        return

    if args.resume:
        run_root = args.resume.resolve()
        if not run_root.is_dir():
            parser.error(f"--resume directory does not exist: {run_root}")
        summaries = read_completed_runs(
            run_root / "summary.csv", args.mode, set(policies))
        print(f"\nResuming: {run_root} ({len(summaries)} runs already complete)")
    else:
        require_free_port(args.port)
        run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        policy_label = "_".join(policies)
        run_root = args.output_root.resolve() / (
            f"{args.mode}_{policy_label}_{run_stamp}_{secrets.token_hex(3)}")
        run_root.mkdir(parents=True, exist_ok=False)
        summaries = []
        print(f"\nOutput directory: {run_root}")

    completed_keys = {
        (row["eviction_policy"], float(row["kv_cache_gb"]), int(row["block_size"]))
        for row in summaries
    }
    for index, config in enumerate(matrix, 1):
        key = (config["policy"], float(config["cache_gb"]),
               int(config["block_size"]))
        if key in completed_keys:
            print(f"\nSkipping {index}/{len(matrix)}: "
                  f"{config['policy'].upper()}, {config['cache_gb']:g} GiB, "
                  f"block size {config['block_size']} "
                  "(already succeeded)")
            continue
        print(f"\nRunning {index}/{len(matrix)}: "
              f"{config['policy'].upper()}, {config['cache_gb']:g} GiB, "
              f"block size {config['block_size']}",
              flush=True)
        result = run_one(config, run_root, args, expected_requests)
        summaries.append(result)
        completed_keys.add(key)
        append_summary(run_root / "summary.csv", result)
        print(
            f"  {result['matching_responses']}/{result['requests']} responses match; "
            f"reuse={result['token_weighted_cached_pct']:.2f}%; "
            f"mean latency={result['mean_latency_s']:.3f}s",
            flush=True,
        )

    create_graphs(summaries, run_root)
    print(f"\nCompleted {len(summaries)} configurations.")
    print(f"Results saved to: {run_root}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExperiment interrupted. Any completed runs were preserved.")
        sys.exit(130)
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)
