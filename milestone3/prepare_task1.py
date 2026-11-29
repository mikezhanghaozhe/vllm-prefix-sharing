"""M3 Task 1: build one trace per workload, in M2's trace format.

Workloads (request IDs are "<workload>-<source>-<turn>"):
- chat:  ShareGPT, cleaned and timed exactly like M2 (milestone2/prepare.py).
- agent: AgentBank trajectories (alfworld, webshop, intercode_bash). The
         records use ShareGPT's {"from", "value"} format, so the same cleaning,
         chat template and Poisson timing apply. The 100 trajectories are
         sampled from the three tasks pooled together, so the mix follows the
         task sizes (4,958 / 3,321 / 200 rows -> about 49 webshop, 48 alfworld,
         3 intercode_bash).
- api:   Qwen-Bailian trace B (qwen_traceB_blksz_16.jsonl): 2 hours of real
         requests, given as timestamps, lengths and 16-token block hashes (no
         text). What we change to replay it:
         1. Window: only requests in [offset_s, offset_s + 120 s) (default: the
            first 120 s, 3,076 rows). The full trace would take 2 hours per
            engine run.
         2. Workload label: rows of type "api" (2,769) and "text" (307) are all
            labelled "api"; the trace's own type field is not used.
         3. Length: requests with input + output > 8,192 tokens (the context we
            use for every workload) are dropped (10 in the default window).
            Rows without hashes would also be dropped (none in trace B).
         4. Prompt: each block hash becomes 16 synthetic token IDs (2 encode the
            hash, 14 are the same filler), cut to input_length. Same hash
            sequence -> same tokens, different hash -> different tokens, so the
            trace's prefix sharing is kept exactly; the real content is not.
         5. Response: output_length synthetic tokens (at least 1), from a range
            that no prompt token uses. They never match a later prompt, so the
            KV of an answer is never reused.
         6. Timing: the trace's timestamps, shifted so the window starts at 0.
            Each row is replayed as its own one-turn request (no think time);
            the window has no follow-up turns (parent_chat_id is always -1).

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
API_WINDOW_S = 120          # replay 2 minutes of the 2-hour Bailian trace (step 1)
BAILIAN_BLOCK = 16          # tokens per hash in the Bailian trace
FIRST_TOKEN = 1000          # synthetic tokens stay inside Qwen's normal vocabulary
# Synthetic token ranges (FIRST_TOKEN + ...), disjoint so they can't be confused:
#   hash tokens   0 .. 29999   (h // 30000 and h % 30000; trace B's hashes are
#                               < 3.9 M, so h // 30000 < 130)
#   filler        30000 .. 30013
#   response      31000 .. 31999


def rename(conversations, workload):
    for conv in conversations:
        for turn in conv["turns"]:
            turn["request_id"] = turn["request_id"].replace("m2-", f"{workload}-", 1)
    return conversations


def bailian_tokens(hash_ids, length):
    """Step 4: 16 tokens per hash (2 encode it, 14 filler), cut to the real
    prompt length (the last block may be partial)."""
    tokens = []
    for h in hash_ids:
        tokens += [FIRST_TOKEN + h // 30000, FIRST_TOKEN + h % 30000]
        tokens += [FIRST_TOKEN + 30000 + j for j in range(BAILIAN_BLOCK - 2)]
    return tokens[:length]


def api_trace(path, context, offset_s=0):
    """Requests in [offset_s, offset_s + API_WINDOW_S) after the trace starts,
    each as a one-turn conversation (steps 1-6 in the module docstring)."""
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    start = min(r["timestamp"] for r in rows) + offset_s
    conversations, too_long = [], 0
    for index, r in enumerate(rows):
        # Step 1 (window); rows without hashes can't be rebuilt (step 3).
        if not 0 <= r["timestamp"] - start < API_WINDOW_S or not r["hash_ids"]:
            continue
        output = max(1, r["output_length"])     # vLLM needs at least 1 output token
        if r["input_length"] + output > context:  # step 3: drop, don't cut
            too_long += 1
            continue
        conversations.append({"source_index": index, "source_id": r["chat_id"], "turns": [{
            "request_id": f"api-{index}-0",    # step 2: every row is "api"
            "prompt_token_ids": bailian_tokens(r["hash_ids"], r["input_length"]),
            "response_token_ids": [FIRST_TOKEN + 31000 + j % 1000 for j in range(output)],  # step 5
            "arrival_s": r["timestamp"] - start,    # step 6: real time, window starts at 0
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
