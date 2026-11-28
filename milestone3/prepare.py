"""Turn a Milestone 3 workload into a trace that milestone2/run.py replays.

Input: the JSONL the workload builders in experiments/ write, one request per
line (see experiments/workload_common.py):
    {"conv_id": 12, "turn": 0, "workload": "agent",
     "prompt_token_ids": [...], "response_token_ids": [...],
     "arrival_time": 3.2,   # absolute send time (Bailian, the mixed trace)
     "delay": 0.8,          # wait exactly this long after the previous answer
                            # (CC-Bench: the session's real tool / user time)
     "think_mean": 1.0}     # wait Exponential(mean) after the previous answer
                            # (AgentBank: environment latency)

Output: the same structure milestone2/prepare.py writes:
    {"model": ..., "context": 32768, "app": "agent", "seed": 0, ...,
     "conversations": [
        {"source_index": 12, "source_id": "agent.12", "workload": "agent",
         "turns": [{"request_id": "agent.12.0", "prompt_token_ids": [...],
                    "response_token_ids": [...], "arrival_s": 3.2},
                   {"request_id": "agent.12.1", ..., "think_s": 0.7}]}]}

Timing of each turn:
  first turn   arrival_s = its arrival_time, or the next time of a Poisson
               process with `rate` sessions per second
  later turns  think_s   = delay, or Exponential(think_mean) (the row's own,
                           else the workload default if the row has no
                           arrival_time)
               arrival_s = arrival_time, if the row has one: sent no earlier
                           than the trace time, and never before the
                           previous answer
Request IDs are "<workload>.<conv_id>.<turn>"; the engine sees
"cmpl-<workload>.<conv_id>.<turn>-0", and vllm.core.block.common.request_tag
recovers the workload and conversation from it.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
# Qwen2.5-0.5B's longest context; the M3 builders cut prompts to fit.
DEFAULT_CONTEXT = 32768


def read_rows(path):
    """Rows of a workload JSONL file, with token IDs interned (one int object
    per token ID) so multi-million-token traces fit in memory."""
    intern = {}
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("prompt_token_ids", "response_token_ids"):
                row[key] = [intern.setdefault(t, t) for t in row[key]]
            rows.append(row)
    return rows


def to_trace(rows, app, *, model=DEFAULT_MODEL, context=DEFAULT_CONTEXT,
             rate=1.0, think_mean=10.0, seed=0, max_sessions=None):
    """Group rows into conversations and give every turn its timing.

    app: name of the workload, used when a row has no "workload" tag.
    rate: sessions per second for sessions without an arrival_time.
    think_mean: mean think time (s) for follow-ups with no timing of their own.
    max_sessions: keep only the first sessions (by start time), for quick runs.
    """
    if rate <= 0 or think_mean <= 0 or context < 1:
        raise ValueError("rate, think_mean and context must be positive")
    by_conv = defaultdict(list)
    for row in rows:
        by_conv[row["conv_id"]].append(row)
    if max_sessions is not None:
        def first_time(conv_id):
            first = min(by_conv[conv_id], key=lambda row: row["turn"])
            return (first.get("arrival_time", 0.0), conv_id)
        keep = sorted(by_conv, key=first_time)[:max_sessions]
        by_conv = {conv_id: by_conv[conv_id] for conv_id in keep}

    rng = random.Random(seed)
    start = 0.0
    conversations = []
    cut = 0
    for conv_id in sorted(by_conv):
        turns_in = sorted(by_conv[conv_id], key=lambda row: row["turn"])
        workload = turns_in[0].get("workload") or app
        turns = []
        for index, row in enumerate(turns_in):
            prompt, response = row["prompt_token_ids"], row["response_token_ids"]
            if not response or len(prompt) + len(response) > context:
                cut += 1
                break  # later turns contain this one, so stop here
            turn = {"request_id": f"{workload}.{conv_id}.{index}",
                    "prompt_token_ids": prompt, "response_token_ids": response}
            if index == 0:
                if "arrival_time" in row:
                    turn["arrival_s"] = float(row["arrival_time"])
                else:
                    start += rng.expovariate(rate)
                    turn["arrival_s"] = start
            else:
                if "delay" in row:
                    turn["think_s"] = max(0.0, float(row["delay"]))
                elif "think_mean" in row:
                    turn["think_s"] = rng.expovariate(1 / float(row["think_mean"]))
                elif "arrival_time" not in row:
                    turn["think_s"] = rng.expovariate(1 / think_mean)
                if "arrival_time" in row:
                    turn["arrival_s"] = float(row["arrival_time"])
            turns.append(turn)
        if turns:
            conversations.append({"source_index": conv_id,
                                  "source_id": f"{workload}.{conv_id}",
                                  "workload": workload, "turns": turns})
    if not conversations:
        raise ValueError(f"No request of {app} fits in {context} tokens")
    return {"model": model, "context": context, "app": app, "seed": seed,
            "rate": rate, "think_mean": think_mean,
            "conversations_cut": cut, "conversations": conversations}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("workload", type=Path, help="workload JSONL (data/*.jsonl)")
    parser.add_argument("output", type=Path, help="trace JSON for milestone2/run.py")
    parser.add_argument("--app", help="workload name (default: file name)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--context", type=int, default=DEFAULT_CONTEXT)
    parser.add_argument("--rate", type=float, default=1.0,
                        help="sessions per second, for sessions without arrival_time")
    parser.add_argument("--think-mean", type=float, default=10.0,
                        help="mean think time (s) for follow-ups without their own timing")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    trace = to_trace(read_rows(args.workload), args.app or args.workload.stem,
                     model=args.model, context=args.context, rate=args.rate,
                     think_mean=args.think_mean, seed=args.seed)
    args.output.write_text(json.dumps(trace), encoding="utf-8")
    turns = sum(len(conv["turns"]) for conv in trace["conversations"])
    print(f"{len(trace['conversations'])} sessions, {turns} requests, "
          f"{trace['conversations_cut']} cut at the {args.context}-token limit")


if __name__ == "__main__":
    main()
