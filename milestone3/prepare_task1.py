"""M3 Task 1: build one trace per workload, in M2's trace format.

Workloads (request IDs are "<workload>-<source>-<turn>"):
- chat:  ShareGPT, cleaned and timed exactly like M2 (milestone2/prepare.py).
- agent: AgentBank trajectories (alfworld, webshop, intercode_bash). The
         records use ShareGPT's {"from", "value"} format, so the same cleaning,
         chat template and Poisson timing apply.
- api:   Qwen-Bailian to-B trace (qwen_traceB_blksz_16.jsonl). It has real
         timestamps, so they are used as is.
         It stores 16-token block hashes instead of text, so each hash becomes
         16 synthetic token IDs: two tokens encode the hash, 14 are filler.
         Identical hash sequences give identical prompts, so prefix sharing is
         preserved. Each request is replayed on its own at its timestamp.

    python milestone3/prepare_task1.py SHAREGPT.json AGENTBANK_DIR TRACE_B.jsonl OUT_DIR
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "milestone2"))
from prepare import prepare  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SETTINGS = {"count": 100, "seed": 42, "start_rate": 2.0, "think_rate": 0.2,
            "context": 8192}
AGENT_TASKS = ["alfworld", "webshop", "intercode_bash"]
API_WINDOW_S = 120          # first two minutes of the 2-hour Bailian trace
BAILIAN_BLOCK = 16          # tokens per hash in the Bailian trace
FIRST_TOKEN = 1000          # synthetic tokens stay inside Qwen's normal vocabulary


def rename(conversations, workload):
    for conv in conversations:
        for turn in conv["turns"]:
            turn["request_id"] = turn["request_id"].replace("m2-", f"{workload}-", 1)
    return conversations


def bailian_tokens(hash_ids, length):
    tokens = []
    for h in hash_ids:
        tokens += [FIRST_TOKEN + h // 30000, FIRST_TOKEN + h % 30000]
        tokens += [FIRST_TOKEN + 30000 + j for j in range(BAILIAN_BLOCK - 2)]
    return tokens[:length]


def api_trace(path, context, offset_s=0):
    """Requests in [offset_s, offset_s + API_WINDOW_S) after the trace starts."""
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    start = min(r["timestamp"] for r in rows) + offset_s
    conversations, too_long = [], 0
    for index, r in enumerate(rows):
        if not 0 <= r["timestamp"] - start < API_WINDOW_S or not r["hash_ids"]:
            continue
        output = max(1, r["output_length"])
        if r["input_length"] + output > context:
            too_long += 1
            continue
        conversations.append({"source_index": index, "source_id": r["chat_id"], "turns": [{
            "request_id": f"api-{index}-0",
            "prompt_token_ids": bailian_tokens(r["hash_ids"], r["input_length"]),
            "response_token_ids": [FIRST_TOKEN + 31000 + j % 1000 for j in range(output)],
            "arrival_s": r["timestamp"] - start,
        }]})
    print(f"api: {len(conversations)} requests in [{offset_s}, {offset_s + API_WINDOW_S}) s, "
          f"dropped {too_long} over the {context}-token limit")
    return conversations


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
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    s = SETTINGS
    agent_records = []
    for task in AGENT_TASKS:
        agent_records += pq.read_table(args.agentbank / f"{task}.parquet").to_pylist()

    traces = {
        "chat": rename(prepare(json.loads(args.sharegpt.read_text(encoding="utf-8")),
                               tokenizer, s["count"], s["seed"], s["start_rate"],
                               s["think_rate"], s["context"]), "chat"),
        "agent": rename(prepare(agent_records, tokenizer, s["count"], s["seed"],
                                s["start_rate"], s["think_rate"], s["context"]), "agent"),
        "api": api_trace(args.trace_b, s["context"]),
    }
    for workload, conversations in traces.items():
        (args.output / f"{workload}-trace.json").write_text(json.dumps(
            {"model": MODEL, **SETTINGS, "workload": workload,
             "conversations": conversations}), encoding="utf-8")


if __name__ == "__main__":
    main()
