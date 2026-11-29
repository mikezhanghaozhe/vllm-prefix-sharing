"""Sensitivity to sending times (offline).

chat and agent have no timestamps, so their sending times are an assumption
(new conversations at 2/s, 5 s mean think time). This replays the same
seed-42 samples with other rates:
- M2 chat alone: start rate and think time varied, LRU/FIFO/LFU;
- M3: agent think time 5 s (ours), 0.5 s and 0.1 s (an environment that
  answers fast), agent alone and both mixes, with the Task 2 finalists.
API keeps its real timestamps.

    python milestone3/timing.py SHAREGPT.json AGENTBANK_DIR runs/m3-task1
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "milestone2"))
import offline  # noqa: E402
import prepare_task1 as p1  # noqa: E402
from mix import API_KEEP_EVERY  # noqa: E402
from prepare import prepare  # noqa: E402

CHAT_TIMINGS = [(2.0, 0.2), (2.0, 2.0), (2.0, 0.05), (0.5, 0.2), (8.0, 0.2)]  # (start_rate, think_rate)
CHAT_BLOCKS = [682, 1365, 5461]
AGENT_THINK_RATES = [0.2, 2.0, 10.0]   # mean think time 5 s, 0.5 s, 0.1 s
BLOCKS = [1365, 5461]
BASELINES = ["LRU", "FIFO", "LFU"]
FINALISTS = ["LRU", "LFU", "OneShotAPIFirst", "FastAge32", "LeCaR", "LeCaR3", "Belady"]
FINDINGS = HERE.parent / "m3-results" / "timing"


def hit_rates(conversations, blocks, policy):
    """Mean hit fraction overall and per workload."""
    rows, _ = offline.run(conversations, blocks, policy)
    out = {"all": offline.summarize(rows)["mean_hit_fraction"]}
    for w in ("chat", "agent", "api"):
        part = [r for r in rows if r["workload"] == w]
        if part:
            out[w] = offline.summarize(part)["mean_hit_fraction"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sharegpt", type=Path)
    parser.add_argument("agentbank", type=Path)
    parser.add_argument("task1", type=Path, help="Folder with api-trace.json")
    args = parser.parse_args()

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(p1.MODEL)
    s = p1.SETTINGS
    sharegpt = json.loads(args.sharegpt.read_text(encoding="utf-8"))
    agent_records = []
    for task in p1.AGENT_TASKS:
        agent_records += pq.read_table(args.agentbank / f"{task}.parquet").to_pylist()
    api = json.loads((args.task1 / "api-trace.json").read_text())["conversations"]

    rows = []
    for start_rate, think_rate in CHAT_TIMINGS:
        chat = p1.rename(prepare(sharegpt, tokenizer, s["count"], s["seed"], start_rate,
                                 think_rate, s["context"]), "chat")
        for blocks in CHAT_BLOCKS:
            for policy in BASELINES:
                rows.append({"experiment": "m2_chat", "start_rate": start_rate,
                             "think_s": 1 / think_rate, "trace": "chat", "blocks": blocks,
                             "policy": policy, **hit_rates(chat, blocks, policy)})

    chat = p1.rename(prepare(sharegpt, tokenizer, s["count"], s["seed"], s["start_rate"],
                             s["think_rate"], s["context"]), "chat")
    for think_rate in AGENT_THINK_RATES:
        agent = p1.rename(prepare(agent_records, tokenizer, s["count"], s["seed"],
                                  s["start_rate"], think_rate, s["context"]), "agent")
        traces = {"agent": (agent, BASELINES),
                  "mix_balanced": (chat + agent + api[::API_KEEP_EVERY], FINALISTS),
                  "mix_full": (chat + agent + api, FINALISTS)}
        for name, (conversations, policies) in traces.items():
            for blocks in BLOCKS:
                for policy in policies:
                    rows.append({"experiment": "m3_agent_think", "start_rate": s["start_rate"],
                                 "think_s": 1 / think_rate, "trace": name, "blocks": blocks,
                                 "policy": policy, **hit_rates(conversations, blocks, policy)})
        print("done agent think", 1 / think_rate, flush=True)

    FINDINGS.mkdir(parents=True, exist_ok=True)
    fields = ["experiment", "start_rate", "think_s", "trace", "blocks", "policy",
              "all", "chat", "agent", "api"]
    with (FINDINGS / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}
                    for r in rows)


if __name__ == "__main__":
    main()
