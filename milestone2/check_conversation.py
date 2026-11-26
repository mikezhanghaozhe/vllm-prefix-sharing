"""Check two real ShareGPT turns with and without intervening eviction."""
import argparse
import asyncio
import json
from itertools import takewhile
from pathlib import Path

from run import run_case


async def check(trace, output):
    size = 16
    for conv in trace["conversations"]:
        if len(conv["turns"]) < 2:
            continue
        first, second = conv["turns"][:2]
        computed = first["prompt_token_ids"] + first["response_token_ids"][:-1]
        prefix = zip(computed, second["prompt_token_ids"])
        shared = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], prefix)) // size
        longest = max(len(t["prompt_token_ids"]) + len(t["response_token_ids"])
                      for t in (first, second))
        capacity = (longest + size - 1) // size
        if shared > len(first["prompt_token_ids"]) // size and capacity < 100:  # zero reserved watermark blocks in the tiny run
            break
    else:
        raise ValueError("Prepare more conversations with two turns and a shared block filled during decoding")

    token = 1 if first["prompt_token_ids"][0] != 1 else 2
    filler = dict(request_id="sanity-pressure", prompt_token_ids=[token] * (capacity * size - 1),
                  response_token_ids=[token])
    for name, requests, limit in (("warm", [first, second], None),
                                  ("tiny", [first, filler, second], capacity)):
        turns = [dict(t, arrival_s=0) for t in requests]
        case = dict(trace, context=capacity * size, conversations=[dict(conv, turns=turns)])
        path = output / name
        await run_case(path, case, "multi", 8.0, size, "LRU", num_blocks=limit)
        events = [json.loads(line) for line in (path / "cache.jsonl").read_text().splitlines()]
        prefills = [e for e in events if e["event"] == "prefill"]
        assert not prefills[0]["hits"] and len(prefills) == len(turns)
        admitted = [(e["block_id"], e["block_hash"]) for e in events if e["event"] == "admit"]
        previous = admitted[:shared]
        hits = [tuple(pair) for pair in prefills[-1]["hits"]]
        if name == "warm":
            assert len(hits) == shared and hits == previous
        else:
            before_filler_prefill = events[:events.index(prefills[1])]
            evicted = {(e["block_id"], e["block_hash"]) for e in before_filler_prefill
                       if e["event"] == "evict"}
            assert len(previous) == shared and set(previous) <= evicted and not hits
        print(f"{name}: ShareGPT row {conv['source_index']}, expected "
              f"{shared if name == 'warm' else 0} hit blocks, observed {len(hits)}. "
              f"Inspect {path / 'cache.jsonl'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    asyncio.run(check(json.loads(args.trace.read_text()), args.output))
