"""Check that the second turn of a real ShareGPT conversation reuses the first
turn's cached blocks, including blocks filled while decoding."""
import argparse
import asyncio
import json
from itertools import takewhile
from pathlib import Path

from run import run_case

BLOCK_SIZE = 16


async def check(trace, output):
    for conv in trace["conversations"]:
        if len(conv["turns"]) < 2:
            continue
        first, second = conv["turns"][:2]
        # KV the first turn computed: its prompt and all but the last output token.
        computed = first["prompt_token_ids"] + first["response_token_ids"][:-1]
        common = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1],
                                          zip(computed, second["prompt_token_ids"])))
        shared = common // BLOCK_SIZE
        if shared > len(first["prompt_token_ids"]) // BLOCK_SIZE:
            break
    else:
        raise ValueError("No two-turn conversation shares a block filled during decoding")

    turns = [dict(turn, arrival_s=0, think_s=0) for turn in (first, second)]
    path = output / "warm"
    await run_case(path, dict(trace, conversations=[dict(conv, turns=turns)]),
                   "multi", 8.0, BLOCK_SIZE, "LRU")
    events = [json.loads(line) for line in (path / "cache.jsonl").read_text().splitlines()]
    prefills = [e for e in events if e["event"] == "prefill"]
    admitted = [(e["block_id"], e["block_hash"]) for e in events if e["event"] == "admit"]
    hits = [tuple(pair) for pair in prefills[-1]["hits"]]
    assert len(prefills) == 2 and not prefills[0]["hits"]
    assert hits == admitted[:shared], (hits, admitted[:shared])
    print(f"ShareGPT row {conv['source_index']}: expected {shared} hit blocks, "
          f"observed {len(hits)}. Inspect {path / 'cache.jsonl'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    asyncio.run(check(json.loads(args.trace.read_text()), args.output))
