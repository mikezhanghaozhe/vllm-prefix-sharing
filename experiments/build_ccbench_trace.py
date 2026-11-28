#!/usr/bin/env python3
"""CC-Bench trajectories -> replayable coding-agent workload (Milestone 3).

CC-Bench-trajectories (zai-org/CC-Bench-trajectories) holds 370 Claude Code
sessions (74 coding tasks x 5 models). Each session is Claude Code's own log:
user messages, tool results, and the assistant's text and tool calls, with
timestamps and the API's token usage.

One request per LLM call
  Claude Code logs one entry per assistant content block; entries with the
  same message id are one LLM call. The prompt of call k is the system
  prompt plus every message before it, rendered with the model's chat
  template (tool calls as <tool_call> JSON, tool results as "tool"
  messages); the response is the call's own text and tool calls. Sidechain
  (sub-agent) and meta entries are left out.

System prompt
  The logs do not contain Claude Code's system prompt and tool definitions,
  but the usage field shows their size: the first call of every session
  already has ~12.3K input tokens. They are identical for every session, so
  we stand them in with one shared block of --system-tokens synthetic tokens
  (same length, same sharing; the content does not matter to the cache).

Timing
  Sessions start as a Poisson process (the client's --rate). Before call k
  the client waits the session's real tool / user time: the timestamp of the
  last log entry before call k minus that of call k-1's last entry (capped
  at --max-delay), stored as "delay".

Output: data/ccbench.jsonl, see workload_common.py for the format.

    python experiments/build_ccbench_trace.py --max-model-len 32768
"""
import argparse
import json
import os
import random
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from workload_common import describe, splice, synthetic_tokens, write_jsonl  # noqa: E402,E501

HF_REPO = "zai-org/CC-Bench-trajectories"
MARKER = "⁣SYSTEM⁣"


def _ts(s: Optional[str]) -> Optional[float]:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for b in content or []:
        if isinstance(b, dict):
            if b.get("type") == "text":
                parts.append(b.get("text", ""))
            elif "content" in b:
                parts.append(_text_of(b["content"]))
        elif isinstance(b, str):
            parts.append(b)
    return "\n".join(p for p in parts if p)


def parse_session(entries: List[Dict[str, Any]]
                  ) -> List[Tuple[str, Any, float, float]]:
    """-> ordered items (kind, payload, t_first, t_last):
        ("msg",  {"role", "content"}, t, t)   a user / tool message
        ("call", "assistant text",    t0, t1) one LLM call
    """
    items: List[Tuple[str, Any, float, float]] = []
    cur_id, cur_parts, t0, t1 = None, [], 0.0, 0.0

    def flush():
        nonlocal cur_id, cur_parts
        if cur_id is not None:
            text = "\n".join(p for p in cur_parts if p)
            if text:
                items.append(("call", text, t0, t1))
        cur_id, cur_parts = None, []

    for e in entries:
        if e.get("isSidechain") or e.get("isMeta"):
            continue
        msg = e.get("message") or {}
        t = _ts(e.get("timestamp")) or (t1 if items or cur_id else 0.0)
        if e.get("type") == "assistant":
            mid = msg.get("id")
            if mid != cur_id:
                flush()
                cur_id, t0 = mid, t
            t1 = t
            for b in msg.get("content") or []:
                if b.get("type") == "text":
                    cur_parts.append(b.get("text", ""))
                elif b.get("type") == "tool_use":
                    cur_parts.append("<tool_call>\n" + json.dumps(
                        {"name": b.get("name"), "arguments": b.get("input")},
                        ensure_ascii=False) + "\n</tool_call>")
        elif e.get("type") == "user":
            flush()
            content = msg.get("content")
            if isinstance(content, list) and any(
                    isinstance(b, dict) and b.get("type") == "tool_result"
                    for b in content):
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "tool_result":
                        items.append(("msg", {"role": "tool",
                                              "content": _text_of(
                                                  b.get("content")) or "(no "
                                              "output)"}, t, t))
            else:
                text = _text_of(content)
                if text:
                    items.append(("msg", {"role": "user", "content": text},
                                  t, t))
    flush()
    return items


def build_requests(tokenizer, items, system_ids: List[int], conv_id: int,
                   category: str, max_model_len: int, max_delay: float,
                   slack: int = 8) -> List[Dict[str, Any]]:
    msgs: List[Dict[str, str]] = [{"role": "system", "content": MARKER}]
    out: List[Dict[str, Any]] = []
    prev_end: Optional[float] = None
    last_msg_t: Optional[float] = None
    for kind, payload, t_first, t_last in items:
        if kind == "msg":
            msgs.append(payload)
            last_msg_t = t_last
            continue
        if len(msgs) == 1:
            continue  # a call before any user message: nothing to answer
        text = tokenizer.apply_chat_template(msgs, tokenize=False,
                                             add_generation_prompt=True)
        prompt = splice(tokenizer, text, MARKER, system_ids)
        response = tokenizer.encode(payload, add_special_tokens=False)
        if not response or len(prompt) + len(response) + slack > max_model_len:
            break
        req: Dict[str, Any] = {"conv_id": conv_id, "turn": len(out),
                               "workload": "coding", "task": category,
                               "prompt_token_ids": prompt,
                               "response_token_ids": response}
        if out:
            ref = last_msg_t if last_msg_t is not None else t_first
            req["delay"] = round(min(max_delay, max(0.0, ref - prev_end)), 3)
        out.append(req)
        msgs.append({"role": "assistant", "content": payload})
        prev_end = t_last
    return out


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--system-tokens", type=int, default=12_000)
    ap.add_argument("--max-model-len", type=int, default=32_768)
    ap.add_argument("--max-delay", type=float, default=300.0)
    ap.add_argument("--models", nargs="*", default=None,
                    help="only sessions of these models (default: all 5)")
    ap.add_argument("--max-sessions", type=int, default=74,
                    help="sessions to keep (default 74, a 20%% sample: every "
                    "call resends a ~12K-token system prompt, so all 370 "
                    "sessions are ~135M prompt tokens)")
    ap.add_argument("--max-calls", type=int, default=None,
                    help="cap on LLM calls per session")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out", default="data/ccbench.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    path = hf_hub_download(HF_REPO, "train.parquet", repo_type="dataset",
                           local_dir=os.path.join(args.raw_dir,
                                                  "CC-Bench-trajectories"))
    rows = pq.read_table(path, columns=["trajectory", "model_name",
                                        "task_category"]).to_pylist()
    if args.models:
        rows = [r for r in rows if r["model_name"] in args.models]
    random.Random(args.seed).shuffle(rows)
    if args.max_sessions:
        rows = rows[:args.max_sessions]

    system_ids = synthetic_tokens("ccbench-system", 0, args.system_tokens)
    reqs: List[Dict[str, Any]] = []
    conv_id = 0
    for r in rows:
        items = parse_session(json.loads(r["trajectory"]))
        if args.max_calls:
            kept, calls = [], 0
            for it in items:
                if it[0] == "call":
                    calls += 1
                    if calls > args.max_calls:
                        break
                kept.append(it)
            items = kept
        out = build_requests(tokenizer, items, system_ids, conv_id,
                             r["task_category"], args.max_model_len,
                             args.max_delay)
        if out:
            reqs += out
            conv_id += 1
    write_jsonl(args.out, reqs)
    describe("ccbench", reqs)


if __name__ == "__main__":
    main()
