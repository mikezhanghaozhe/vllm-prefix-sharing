#!/usr/bin/env python3
"""Qwen-Bailian production traces -> replayable workloads (Milestone 3).

alibaba-edu/qwen-bailian-usagetraces-anon (KVCache@ATC'25) has four two-hour
traces of a Qwen serving cluster: to-C chat (traceA), to-B API automation
(traceB), reasoning chat (thinking) and code generation (coder). Each
request has a real arrival timestamp, input / output lengths, its session
(chat_id / parent_chat_id / turn) and the salted hash of every 16-token block
of its prompt, taken after the chat template was applied. There is no text.

Hashes -> tokens
  Every block hash id becomes 16 synthetic token ids (deterministic per
  trace and id, see workload_common.synthetic_tokens), so two requests
  share exactly the token prefixes the original requests shared and vLLM's
  own content hashes reproduce the production cache-hit pattern. The last,
  partial block is cut to the request's input length.

Responses
  vLLM also caches the blocks a request fills while decoding, which is how a
  conversation's next turn hits the previous answer. When the next request
  of the session extends this request's prompt (same leading block hashes),
  the response is taken from that request's tokens, and this request's
  partial last block is made consistent with it (the trace FAQ: that block
  only becomes full, with a new hash, once the answer is appended).
  Otherwise the response is fresh synthetic tokens of the recorded output
  length. Thinking traces strip <think> tokens between turns, so their
  responses match the next turn only partly, as in production.

Timing
  Every request keeps its real arrival time relative to --start
  ("arrival_time"); later turns of a session are also sent no earlier than
  the previous turn's response (the client is closed-loop).

    python experiments/build_bailian_trace.py \
        --trace bailian_api=data/raw/bailian/qwen_traceB_blksz_16.jsonl \
        --duration 600 --out data/bailian_api.jsonl
"""
import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from workload_common import describe, hash_str, synthetic_tokens, write_jsonl  # noqa: E402,E501

BLOCK = 16
NAMES = {"traceA": "bailian_chat", "traceB": "bailian_api",
         "thinking": "bailian_think", "coder": "bailian_coder"}


class TokenMap:
    """hash id -> 16 synthetic tokens, memoised (ids repeat a lot)."""

    def __init__(self, namespace: str) -> None:
        self.ns = namespace
        self._cache: Dict[int, List[int]] = {}

    def block(self, h: int) -> List[int]:
        b = self._cache.get(h)
        if b is None:
            b = self._cache[h] = synthetic_tokens(self.ns, h, BLOCK)
        return b

    def prompt(self, hash_ids: List[int], length: int, key: int) -> List[int]:
        out: List[int] = []
        for h in hash_ids:
            out += self.block(h)
        if len(out) < length:  # trace shorter than input_length: pad
            out += synthetic_tokens(self.ns + "/pad", key, length - len(out))
        return out[:length]


def load(path: str) -> List[Dict[str, Any]]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def sessions_of(rows: List[Dict[str, Any]]) -> Dict[int, int]:
    """chat_id -> root chat_id (earliest ancestor present in the trace)."""
    parent = {r["chat_id"]: r["parent_chat_id"] for r in rows}
    root: Dict[int, int] = {}
    for cid in parent:
        path, c = [], cid
        while c not in root and parent.get(c, -1) in parent:
            path.append(c)
            c = parent[c]
        r = root.get(c, c)
        for p in path + [c]:
            root[p] = r
    return root


def build(rows: List[Dict[str, Any]], name: str, start: float,
          duration: Optional[float], sample: float, max_output: Optional[int],
          max_model_len: int, conv_offset: int = 0
          ) -> List[Dict[str, Any]]:
    root = sessions_of(rows)
    end = start + duration if duration else float("inf")
    keep = [r for r in rows if start <= r["timestamp"] < end]
    if sample < 1.0:
        thr = int(sample * 10_000)
        keep = [r for r in keep
                if hash_str(f"{name}/{root[r['chat_id']]}") % 10_000 < thr]
    keep.sort(key=lambda r: r["timestamp"])
    tmap = TokenMap(name)

    by_session: Dict[int, List[Dict[str, Any]]] = {}
    for r in keep:
        by_session.setdefault(root[r["chat_id"]], []).append(r)

    out: List[Dict[str, Any]] = []
    conv_ids: Dict[int, int] = {}
    for sroot, reqs in sorted(by_session.items(),
                              key=lambda kv: kv[1][0]["timestamp"]):
        conv_ids[sroot] = conv_offset + len(conv_ids)
        toks = [tmap.prompt(r["hash_ids"], r["input_length"], r["chat_id"])
                for r in reqs]
        turn = 0
        for i, r in enumerate(reqs):
            n_out = r["output_length"]
            if max_output is not None:
                n_out = min(n_out, max_output)
            n_out = max(n_out, 1)
            prompt = toks[i]
            response: List[int] = []
            child = next((j for j in range(i + 1, len(reqs))
                          if reqs[j]["parent_chat_id"] == r["chat_id"]), None)
            if child is not None:
                nf = r["input_length"] // BLOCK
                nxt = toks[child]
                L = len(prompt)
                if (len(nxt) >= L and
                        reqs[child]["hash_ids"][:nf] == r["hash_ids"][:nf]):
                    prompt = prompt[:nf * BLOCK] + nxt[nf * BLOCK:L]
                    response = nxt[L:L + n_out]
            if len(response) < n_out:
                response += synthetic_tokens(name + "/resp", r["chat_id"],
                                             n_out - len(response))
            if len(prompt) + len(response) + 8 > max_model_len:
                continue
            out.append({"conv_id": conv_ids[sroot], "turn": turn,
                        "workload": name, "task": r.get("type"),
                        "arrival_time": round(r["timestamp"] - start, 3),
                        "prompt_token_ids": prompt,
                        "response_token_ids": response})
            turn += 1
    return out


def parse_trace_arg(spec: str) -> Tuple[str, str]:
    if "=" in spec:
        name, path = spec.split("=", 1)
        return name, path
    base = os.path.basename(spec)
    for key, name in NAMES.items():
        if key in base:
            return name, spec
    return os.path.splitext(base)[0], spec


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--trace", required=True,
                    help="name=path of a Bailian trace file (name defaults to "
                    "bailian_chat/api/think/coder from the file name)")
    ap.add_argument("--start", type=float, default=0.0,
                    help="window start (s into the trace)")
    ap.add_argument("--duration", type=float, default=600.0,
                    help="window length (s); 0 = whole trace")
    ap.add_argument("--session-sample", type=float, default=1.0,
                    help="keep this fraction of sessions (whole sessions)")
    ap.add_argument("--max-output", type=int, default=None)
    ap.add_argument("--max-model-len", type=int, default=32_768)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    name, path = parse_trace_arg(args.trace)
    reqs = build(load(path), name, args.start, args.duration or None,
                 args.session_sample, args.max_output, args.max_model_len)
    write_jsonl(args.out, reqs)
    describe(name, reqs)


if __name__ == "__main__":
    main()
