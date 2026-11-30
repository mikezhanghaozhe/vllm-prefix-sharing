"""M3 stress test on the engine: a focused subset of adaptivity.py's environments.

One held-out sample (seed 1, Bailian window at 1200 s). Around a centre point
(50% API, 2 new conversations/s, 5 s think time, 5,461 blocks) one factor
changes at a time, plus the weak spot found offline (75% API, 1,365 blocks).
Each environment runs LRU, FIFO, LFU, LeCaR and LeCaR3 on the engine; the
offline prediction is written next to each result.

    python milestone3/run_adaptivity.py SHAREGPT.json AGENTBANK_DIR TRACE_B.jsonl OUT_DIR
"""
import argparse
import asyncio
import csv
import json
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "milestone2"))
import offline  # noqa: E402
import prepare_task1 as p1  # noqa: E402
from adaptivity import WINDOW_SPACING_S, build_mix  # noqa: E402
from analyze import measure  # noqa: E402
from prepare import prepare  # noqa: E402
from run import run_case  # noqa: E402

SEED = 1
CENTRE = {"api_share": 0.5, "start_rate": 2.0, "think": (5.0, 5.0), "blocks": 5461}
CHANGES = [{}, {"api_share": 0.0}, {"api_share": 0.25}, {"api_share": 0.75},
           {"start_rate": 1.0}, {"start_rate": 4.0},
           {"think": (1.0, 1.0)}, {"think": (20.0, 20.0)}, {"think": (5.0, 0.5)},
           {"blocks": 1365}, {"blocks": 16384},
           {"api_share": 0.75, "blocks": 1365}]       # weak spot found offline
GIB = {1365: 0.25, 5461: 1.0, 16384: 3.0}             # 196,608 bytes per block
POLICIES = {"LRU": "LRU", "FIFO": "FIFO", "LFU": "LFU", "LECAR": "LeCaR",
            "LECAR3": "LeCaR3"}                       # engine name -> offline name
RESULTS = HERE.parent / "m3-results" / "adaptivity_engine"


def name(env):
    chat, agent = env["think"]
    return (f"api{env['api_share']:g}_start{env['start_rate']:g}_think{chat:g}-{agent:g}"
            f"_blocks{env['blocks']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sharegpt", type=Path)
    parser.add_argument("agentbank", type=Path)
    parser.add_argument("trace_b", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(p1.MODEL)
    count, context = p1.SETTINGS["count"], p1.SETTINGS["context"]
    sharegpt = json.loads(args.sharegpt.read_text(encoding="utf-8"))
    agent_records = []
    for task in p1.AGENT_TASKS:
        agent_records += pq.read_table(args.agentbank / f"{task}.parquet").to_pylist()
    api = p1.api_trace(args.trace_b, context, offset_s=SEED * WINDOW_SPACING_S)

    envs = [{**CENTRE, **change} for change in CHANGES]
    traces = {}
    for env in envs:
        chat_think, agent_think = env["think"]
        chat = p1.rename(prepare(sharegpt, tokenizer, count, SEED, env["start_rate"],
                                 1 / chat_think, context), "chat")
        agent = p1.rename(prepare(agent_records, tokenizer, count, SEED, env["start_rate"],
                                  1 / agent_think, context), "agent")
        conversations = build_mix(chat, agent, api, env["api_share"], SEED)
        traces[name(env)] = {"model": p1.MODEL, **p1.SETTINGS, "workload": name(env),
                             "conversations": conversations}

    async def run():
        for env in envs:
            for policy in POLICIES:
                path = args.output / f"{name(env)}_{policy.lower()}"
                if (path / "requests.json").exists():
                    continue  # finished in an earlier run
                print(f"Running {path}", flush=True)
                await run_case(path, traces[name(env)], "multi", GIB[env["blocks"]], 16, policy)

    asyncio.run(run())

    rows = []
    for env in envs:
        conversations = traces[name(env)]["conversations"]
        for policy, offline_name in POLICIES.items():
            path = args.output / f"{name(env)}_{policy.lower()}"
            requests = json.loads((path / "requests.json").read_text())
            per_request, _, _, evictions = measure(
                requests, map(json.loads, (path / "cache.jsonl").open()))
            predicted = offline.summarize(
                offline.run(conversations, env["blocks"], offline_name)[0])
            rows.append({"api_share": env["api_share"], "start_rate": env["start_rate"],
                         "chat_think_s": env["think"][0], "agent_think_s": env["think"][1],
                         "blocks": env["blocks"], "policy": policy,
                         "engine_hit": round(mean(r["hit_fraction"] for r in per_request), 4),
                         "offline_hit": round(predicted["mean_hit_fraction"], 4),
                         "evictions": evictions})
        print(name(env), {r["policy"]: r["engine_hit"] for r in rows[-len(POLICIES):]},
              flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(rows)


def plot(rows):
    """LeCaR3 − best of LRU/FIFO/LFU, in points, per environment (rows as in results.csv)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    envs = {}
    for r in rows:
        env = {"api_share": float(r["api_share"]), "start_rate": float(r["start_rate"]),
               "think": (float(r["chat_think_s"]), float(r["agent_think_s"])),
               "blocks": int(r["blocks"])}
        envs.setdefault(name(env), {})[r["policy"]] = r
    labels, engine_gain, offline_gain = [], [], []
    for env_name, part in envs.items():
        for gains, key in ((engine_gain, "engine_hit"), (offline_gain, "offline_hit")):
            best = max(float(part[b][key]) for b in ("LRU", "FIFO", "LFU"))
            gains.append(100 * (float(part["LECAR3"][key]) - best))
        labels.append(env_name.replace("_", "\n"))
    fig, ax = plt.subplots(figsize=(14, 4.5), layout="constrained")
    x = range(len(labels))
    ax.bar([i - 0.2 for i in x], engine_gain, width=0.4, label="engine")
    ax.bar([i + 0.2 for i in x], offline_gain, width=0.4, label="offline")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xticks(list(x), labels, fontsize=7)
    ax.set(ylabel="LeCaR3 − best of LRU/FIFO/LFU (points)",
           title="Stress test on the engine (seed 1), with the offline prediction")
    ax.legend()
    fig.savefig(RESULTS / "adaptivity_engine.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
