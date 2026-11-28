"""Helpers shared by the M3 workload builders.

Every builder writes the same JSONL format as build_chat_workload.py, one
request per line, usable both as the simulator trace and as the client
workload:

    {"conv_id": 12, "turn": 0, "workload": "agent",
     "prompt_token_ids": [...], "response_token_ids": [...],
     # optional timing, all in seconds (see milestone3/prepare.py):
     "arrival_time": 3.2,   # absolute send time (turn 0: session start;
                            # later turns: not before this time)
     "delay": 0.8,          # wait this long after the previous turn's
                            # response before sending this turn
     "think_mean": 1.0}     # or: wait Exponential(think_mean)

`conv_id` groups the requests of one session (conversation, agent
trajectory, coding session); `turn` orders them.
"""
import json
import os
import statistics
from typing import Any, Dict, Iterable, List, Sequence

# Synthetic token ids are drawn from [_TOK_LO, _TOK_HI): ordinary Qwen2.5
# vocabulary entries, clear of the special tokens (>= 151643).
_TOK_LO = 1000
_TOK_HI = 150_000
_MASK = (1 << 64) - 1


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
    return z ^ (z >> 31)


def synthetic_tokens(namespace: str, key: int, n: int) -> List[int]:
    """n deterministic pseudo-random token ids for (namespace, key). Equal
    inputs give equal tokens; different inputs give (with overwhelming
    probability) different tokens, so vLLM's content hashes reproduce the
    sharing structure of whatever the keys stand for."""
    seed = _splitmix64(hash_str(namespace) ^ (key * 0x9E3779B1 & _MASK))
    span = _TOK_HI - _TOK_LO
    out = []
    for j in range(n):
        out.append(_TOK_LO + _splitmix64(seed + j) % span)
    return out


def hash_str(s: str) -> int:
    """Stable (process-independent) 64-bit hash of a string."""
    h = 1469598103934665603
    for b in s.encode():
        h = ((h ^ b) * 1099511628211) & _MASK
    return h


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
            n += 1
    return n


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def describe(name: str, requests: Sequence[Dict[str, Any]]) -> str:
    if not requests:
        return f"{name}: 0 requests"
    plen = [len(r["prompt_token_ids"]) for r in requests]
    rlen = [len(r["response_token_ids"]) for r in requests]
    convs = len({r["conv_id"] for r in requests})
    msg = (f"{name}: {convs} sessions, {len(requests)} requests "
           f"({len(requests) / convs:.1f}/session), prompt tokens mean "
           f"{statistics.mean(plen):.0f} / median "
           f"{statistics.median(plen):.0f} / max {max(plen)}, response "
           f"tokens mean {statistics.mean(rlen):.0f}, total prompt tokens "
           f"{sum(plen) / 1e6:.2f}M")
    print(msg)
    return msg


def splice(tokenizer, text: str, marker: str,
           replacement: List[int]) -> List[int]:
    """Tokenize `text` with `marker` replaced by the token ids
    `replacement` (used to put a synthetic system prompt inside a chat
    template). The marker must appear exactly once."""
    left, sep, right = text.partition(marker)
    assert sep and marker not in right, "marker must appear exactly once"
    return (tokenizer.encode(left, add_special_tokens=False) + replacement +
            tokenizer.encode(right, add_special_tokens=False))
