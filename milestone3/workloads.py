"""Build Milestone 3 workload traces in the Milestone 2 trace format.

    python milestone3/workloads.py agentbank OUT.json --seed 0
    python milestone3/workloads.py ccbench   OUT.json --seed 0
    python milestone3/workloads.py bailian   OUT.json --trace qwen_traceA_blksz_16.jsonl \
        --workload bailian_chat --start 0

Request ids are "<workload>@<conversation>-<turn>". The first turn of every
conversation has "arrival_s"; later turns have "think_s" (pause after the
previous response) or, for Bailian's real timestamps, "arrival_s" as well.
"""
import argparse
import json
import os
import random
from datetime import datetime
from pathlib import Path

# ----------------------------------------------------------- synthetic tokens
# Synthetic token ids come from [_TOK_LO, _TOK_HI): ordinary Qwen2.5
# vocabulary entries, clear of the special tokens (>= 151643).
_TOK_LO = 1000
_TOK_HI = 150_000
_MASK = (1 << 64) - 1


def _splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & _MASK
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
    return z ^ (z >> 31)


def hash_str(s):
    """Stable (process-independent) 64-bit hash of a string."""
    h = 1469598103934665603
    for b in s.encode():
        h = ((h ^ b) * 1099511628211) & _MASK
    return h


def synthetic_tokens(namespace, key, n):
    """n deterministic pseudo-random token ids for (namespace, key). Equal
    inputs give equal tokens, so vLLM's content hashes reproduce the sharing
    structure of whatever the keys stand for."""
    seed = _splitmix64(hash_str(namespace) ^ (key * 0x9E3779B1 & _MASK))
    return [_TOK_LO + _splitmix64(seed + j) % (_TOK_HI - _TOK_LO)
            for j in range(n)]


def splice(tokenizer, text, marker, replacement):
    """Tokenize `text` with `marker` replaced by the token ids `replacement`
    (puts a synthetic system prompt inside a chat template)."""
    left, sep, right = text.partition(marker)
    assert sep and marker not in right, "marker must appear exactly once"
    return (tokenizer.encode(left, add_special_tokens=False) + replacement +
            tokenizer.encode(right, add_special_tokens=False))


def write(args, workload, conversations):
    """conversations: [(source_id, [turn, ...])] with each turn holding the
    token ids and its timing key. Writes the Milestone 2 trace format."""
    out = []
    for index, (source_id, turns) in enumerate(conversations):
        for t, turn in enumerate(turns):
            turn["request_id"] = f"{workload}@{index}-{t}"
        out.append({"source_index": index, "source_id": source_id,
                    "turns": turns})
    Path(args.output).write_text(json.dumps({
        "model": args.model, "context": args.max_model_len, "seed": args.seed,
        "workload": workload, "conversations": out}), encoding="utf-8")
    turns = [t for c in out for t in c["turns"]]
    prompt = [len(t["prompt_token_ids"]) for t in turns]
    last = max(t.get("arrival_s", 0) for t in turns)
    print(f"{workload}: {len(out)} conversations, {len(turns)} requests, "
          f"prompt tokens mean {sum(prompt) / len(prompt):.0f} / max "
          f"{max(prompt)}, total prompt tokens {sum(prompt)}, "
          f"last arrival {last:.1f}s")


def poisson_starts(conversations, rate, rng):
    start = 0.0
    for _, turns in conversations:
        start += rng.expovariate(rate)
        turns[0]["arrival_s"] = start


# ------------------------------------------------------------------ AgentBank
AGENTBANK_TASKS = ["alfworld", "webshop", "mind2web", "intercode_sql",
                   "intercode_bash", "hotpotqa", "gsm8k", "apps"]
ROLE = {"human": "user", "user": "user", "gpt": "assistant",
        "assistant": "assistant"}
INSTRUCTION = (
    "You are an autonomous agent that solves tasks by interacting with an "
    "environment. At each step, think about the current situation, then "
    "output exactly one action in the format used in the examples. The "
    "environment replies with an observation. Continue until the task is "
    "solved.\n\nEnvironment: {task}\n")


def normalise(conversations):
    """-> [(role, text)] alternating user/assistant, starting with the user
    (the task / first observation), ending with an assistant step."""
    turns = []
    for t in conversations or []:
        role = ROLE.get(str(t.get("from", "")).lower())
        text = (t.get("value") or "").strip()
        expected = "user" if len(turns) % 2 == 0 else "assistant"
        if role != expected or not text:
            break
        turns.append((role, text))
    if len(turns) % 2:
        turns.pop()
    return turns or None


def system_prompt(tokenizer, task, demos, max_demo_tokens):
    """Fixed instruction plus held-out demonstration trajectories of the task:
    the prompt every step of the task's trajectories starts with."""
    text = INSTRUCTION.format(task=task)
    for i, demo in enumerate(demos):
        lines = [f"\nExample {i + 1}:"]
        for role, msg in demo:
            lines.append(("Observation: " if role == "user" else "Agent: ") + msg)
        body = "\n".join(lines)
        ids = tokenizer.encode(body, add_special_tokens=False)
        if len(ids) > max_demo_tokens:
            body = tokenizer.decode(ids[:max_demo_tokens])
        text += body + "\n"
    return text


def build_agent_requests(tokenizer, system, turns, max_model_len, slack=8):
    """One request per agent step; stops at the first step that does not fit
    the context window."""
    msgs = [{"role": "system", "content": system}]
    out = []
    for k in range(0, len(turns), 2):
        msgs.append({"role": "user", "content": turns[k][1]})
        text = tokenizer.apply_chat_template(msgs, tokenize=False,
                                             add_generation_prompt=True)
        prompt = tokenizer.encode(text, add_special_tokens=False)
        response = tokenizer.encode(turns[k + 1][1], add_special_tokens=False)
        if not response or len(prompt) + len(response) + slack > max_model_len:
            break
        out.append({"prompt_token_ids": prompt, "response_token_ids": response})
        msgs.append({"role": "assistant", "content": turns[k + 1][1]})
    return out


def load_task(task, raw_dir):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("Solaris99/AgentBank",
                           f"{task}/train-00000-of-00001.parquet",
                           repo_type="dataset",
                           local_dir=os.path.join(raw_dir, "AgentBank"))
    return pq.read_table(path, columns=["conversations"]).column(
        "conversations").to_pylist()


def agentbank(args, tokenizer, rng):
    tasks = sorted(args.tasks)
    quota = {t: args.num_trajectories // len(tasks) +
             (1 if i < args.num_trajectories % len(tasks) else 0)
             for i, t in enumerate(tasks)}
    sessions = []
    for task in tasks:
        rows = [(i, n) for i, n in enumerate(map(normalise,
                                                 load_task(task, args.raw_dir)))
                if n]
        rng.shuffle(rows)
        demos, pool = rows[:args.icl_examples], rows[args.icl_examples:]
        system = system_prompt(tokenizer, task, [d for _, d in demos],
                               args.max_demo_tokens)
        sessions += [(f"{task}/{row}", turns, system)
                     for row, turns in pool[:quota[task]]]
    rng.shuffle(sessions)  # interleave tasks in arrival order
    conversations = []
    for source_id, turns, system in sessions:
        reqs = build_agent_requests(tokenizer, system, turns, args.max_model_len)
        if reqs:
            conversations.append((source_id, reqs))
    poisson_starts(conversations, args.rate, rng)
    for _, turns in conversations:
        for turn in turns[1:]:
            # Tool / environment latency between agent steps.
            turn["think_s"] = rng.expovariate(1 / args.step_delay)
    write(args, "agent", conversations)


# ------------------------------------------------------------------- CC-Bench
MARKER = "⁣SYSTEM⁣"


def _ts(s):
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def _text_of(content):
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


def parse_session(entries):
    """-> ordered items (kind, payload, t_first, t_last):
        ("msg",  {"role", "content"}, t, t)   a user / tool message
        ("call", "assistant text",    t0, t1) one LLM call
    Claude Code logs one entry per content block; entries with the same
    message id are one LLM call. Sidechain and meta entries are left out."""
    items = []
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
                        items.append(("msg", {"role": "tool", "content": _text_of(
                            b.get("content")) or "(no output)"}, t, t))
            else:
                text = _text_of(content)
                if text:
                    items.append(("msg", {"role": "user", "content": text}, t, t))
    flush()
    return items


def build_coding_requests(tokenizer, items, system_ids, max_model_len,
                          max_delay, slack=8):
    """One request per LLM call: the system prompt plus every message before
    it. Later calls wait the session's real tool / user time (capped)."""
    msgs = [{"role": "system", "content": MARKER}]
    out = []
    prev_end = last_msg_t = None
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
        req = {"prompt_token_ids": prompt, "response_token_ids": response}
        if out:
            ref = last_msg_t if last_msg_t is not None else t_first
            req["think_s"] = round(min(max_delay, max(0.0, ref - prev_end)), 3)
        out.append(req)
        msgs.append({"role": "assistant", "content": payload})
        prev_end = t_last
    return out


def ccbench(args, tokenizer, rng):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("zai-org/CC-Bench-trajectories", "train.parquet",
                           repo_type="dataset",
                           local_dir=os.path.join(args.raw_dir,
                                                  "CC-Bench-trajectories"))
    rows = pq.read_table(path, columns=["trajectory", "model_name",
                                        "task_category"]).to_pylist()
    rng.shuffle(rows)
    # Claude Code's system prompt and tool definitions are not in the logs;
    # one shared block of synthetic tokens of the same size stands in.
    system_ids = synthetic_tokens("ccbench-system", 0, args.system_tokens)
    conversations = []
    for row in rows[:args.max_sessions]:
        items, calls = [], 0
        for item in parse_session(json.loads(row["trajectory"])):
            if item[0] == "call":
                calls += 1
                if calls > args.max_calls:
                    break
            items.append(item)
        reqs = build_coding_requests(tokenizer, items, system_ids,
                                     args.max_model_len, args.max_delay)
        if reqs:
            conversations.append(
                (f"{row['model_name']}/{row['task_category']}", reqs))
    poisson_starts(conversations, args.rate, rng)
    write(args, "coding", conversations)


# -------------------------------------------------------------------- Bailian
BLOCK = 16


class TokenMap:
    """hash id -> 16 synthetic tokens, memoised (ids repeat a lot)."""

    def __init__(self, namespace):
        self.ns = namespace
        self._cache = {}

    def block(self, h):
        b = self._cache.get(h)
        if b is None:
            b = self._cache[h] = synthetic_tokens(self.ns, h, BLOCK)
        return b

    def prompt(self, hash_ids, length, key):
        out = []
        for h in hash_ids:
            out += self.block(h)
        if len(out) < length:  # trace shorter than input_length: pad
            out += synthetic_tokens(self.ns + "/pad", key, length - len(out))
        return out[:length]


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def sessions_of(rows):
    """chat_id -> root chat_id (earliest ancestor present in the trace)."""
    parent = {r["chat_id"]: r["parent_chat_id"] for r in rows}
    root = {}
    for cid in parent:
        path, c = [], cid
        while c not in root and parent.get(c, -1) in parent:
            path.append(c)
            c = parent[c]
        r = root.get(c, c)
        for p in path + [c]:
            root[p] = r
    return root


def bailian(args, tokenizer, rng):
    name = args.workload
    rows = load(args.trace)
    root = sessions_of(rows)
    end = args.start + args.duration
    keep = [r for r in rows if args.start <= r["timestamp"] < end]
    if args.session_sample < 1.0:
        thr = int(args.session_sample * 10_000)
        keep = [r for r in keep
                if hash_str(f"{name}/{root[r['chat_id']]}") % 10_000 < thr]
    keep.sort(key=lambda r: r["timestamp"])
    tmap = TokenMap(name)
    by_session = {}
    for r in keep:
        by_session.setdefault(root[r["chat_id"]], []).append(r)

    conversations = []
    for sroot, reqs in sorted(by_session.items(),
                              key=lambda kv: kv[1][0]["timestamp"]):
        toks = [tmap.prompt(r["hash_ids"], r["input_length"], r["chat_id"])
                for r in reqs]
        turns = []
        for i, r in enumerate(reqs):
            n_out = max(min(r["output_length"], args.max_output), 1)
            prompt = toks[i]
            response = []
            # When the session's next request extends this prompt, take the
            # response from it so vLLM's decode blocks are reused as in
            # production; otherwise use fresh synthetic tokens.
            child = next((j for j in range(i + 1, len(reqs))
                          if reqs[j]["parent_chat_id"] == r["chat_id"]), None)
            if child is not None:
                nf = r["input_length"] // BLOCK
                nxt = toks[child]
                n = len(prompt)
                if (len(nxt) >= n and
                        reqs[child]["hash_ids"][:nf] == r["hash_ids"][:nf]):
                    prompt = prompt[:nf * BLOCK] + nxt[nf * BLOCK:n]
                    response = nxt[n:n + n_out]
            if len(response) < n_out:
                response += synthetic_tokens(name + "/resp", r["chat_id"],
                                             n_out - len(response))
            if len(prompt) + len(response) + 8 > args.max_model_len:
                continue
            turns.append({"prompt_token_ids": prompt,
                          "response_token_ids": response,
                          "arrival_s": round(r["timestamp"] - args.start, 3)})
        if turns:
            conversations.append((str(sroot), turns))
    write(args, name, conversations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="kind", required=True)
    for kind, context in (("agentbank", 8192), ("ccbench", 32768),
                          ("bailian", 32768)):
        p = sub.add_parser(kind)
        p.add_argument("output", type=Path)
        p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--max-model-len", type=int, default=context)
        p.add_argument("--raw-dir", default="data/raw")
    a = sub.choices["agentbank"]
    a.add_argument("--tasks", nargs="+", default=AGENTBANK_TASKS)
    a.add_argument("--num-trajectories", type=int, default=150)
    a.add_argument("--icl-examples", type=int, default=2)
    a.add_argument("--max-demo-tokens", type=int, default=1500)
    a.add_argument("--rate", type=float, default=0.5,
                   help="Trajectory arrival rate (per second)")
    a.add_argument("--step-delay", type=float, default=1.0,
                   help="Mean tool / environment latency between steps (s)")
    c = sub.choices["ccbench"]
    c.add_argument("--system-tokens", type=int, default=12_000)
    c.add_argument("--max-sessions", type=int, default=20)
    c.add_argument("--max-calls", type=int, default=30)
    c.add_argument("--max-delay", type=float, default=30.0)
    c.add_argument("--rate", type=float, default=0.1,
                   help="Session arrival rate (per second)")
    b = sub.choices["bailian"]
    b.add_argument("--trace", required=True)
    b.add_argument("--workload", required=True)
    b.add_argument("--start", type=float, default=0.0)
    b.add_argument("--duration", type=float, default=300.0)
    b.add_argument("--session-sample", type=float, default=1.0)
    b.add_argument("--max-output", type=int, default=512)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rng = random.Random(args.seed)
    {"agentbank": agentbank, "ccbench": ccbench, "bailian": bailian}[args.kind](
        args, tokenizer, rng)


if __name__ == "__main__":
    main()
