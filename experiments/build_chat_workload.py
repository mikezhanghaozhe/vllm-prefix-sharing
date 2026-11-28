#!/usr/bin/env python3
"""ShareGPT chat workload for Milestone 3, from a Milestone 2 trace.

Milestone 2's prepare.py already cleans ShareGPT (the slides' rules) and
tokenizes every turn with the chat template. This writes its conversations
in the Milestone 3 workload format (see workload_common.py), one request per
line, without timing: milestone3/prepare.py and build_mixed_workload.py give
chat sessions their own start rate and think time.

    python milestone2/prepare.py ShareGPT_V3_unfiltered_cleaned_split.json \
        data/sharegpt-1000.json --count 1000 --seed 42 --context 8192
    python experiments/build_chat_workload.py data/sharegpt-1000.json \
        data/sharegpt_multi.jsonl
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from workload_common import describe, write_jsonl  # noqa: E402


def to_rows(trace, workload="chat"):
    rows = []
    for conv_id, conv in enumerate(trace["conversations"]):
        for turn, entry in enumerate(conv["turns"]):
            rows.append({"conv_id": conv_id, "turn": turn, "workload": workload,
                         "prompt_token_ids": entry["prompt_token_ids"],
                         "response_token_ids": entry["response_token_ids"]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", help="trace JSON written by milestone2/prepare.py")
    parser.add_argument("out", help="workload JSONL")
    parser.add_argument("--workload", default="chat")
    args = parser.parse_args()
    with open(args.trace, encoding="utf-8") as handle:
        rows = to_rows(json.load(handle), args.workload)
    write_jsonl(args.out, rows)
    describe(args.out, rows)


if __name__ == "__main__":
    main()
