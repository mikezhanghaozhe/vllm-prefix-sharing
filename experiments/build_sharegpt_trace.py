#!/usr/bin/env python3
"""Turn the ShareGPT dataset into replayable workloads (Milestone 2, Task 1/2).

For every sampled conversation and every turn k we render the chat template
over the history (user_0, assistant_0, ..., user_k) with
add_generation_prompt=True, tokenize it, and pair it with the recorded
assistant_k response. That is exactly what a chatbot front-end sends to a
server: turn k+1's prompt contains the whole conversation so far, so it shares
a long prefix with turn k's prompt + response.

Prompts are stored as TOKEN IDS. This freezes the chat-template output
(e.g. Llama-3.2's template embeds today's date via strftime_now, which would
otherwise change between building the trace and serving it) and lets the
simulator match requests by exact token ids.

Output (JSONL, one request per line, usable both as the server's simulator
trace and as the client's workload):
    {"conv_id": 12, "turn": 0, "prompt_token_ids": [...],
     "response_token_ids": [...]}

Two files are written from the SAME sampled conversations so the single-turn
and multi-turn experiments are comparable:
    sharegpt_single.jsonl   first turn of each conversation only
    sharegpt_multi.jsonl    all turns of each conversation

Usage:
    python experiments/build_sharegpt_trace.py --model Qwen/Qwen2.5-0.5B-Instruct \
        --num-conversations 1000 --out-dir data
(downloads ShareGPT_V3_unfiltered_cleaned_split.json from Hugging Face unless
--input is given; the file is ~650 MB and json.load needs a few GB of RAM.)
"""
import argparse
import json
import os
import random
import statistics
from typing import Any, Dict, List, Optional, Tuple

ROLE_MAP = {
    "human": "user", "user": "user",
    "gpt": "assistant", "chatgpt": "assistant", "assistant": "assistant",
    "bing": "assistant", "bard": "assistant",
}
HF_REPO = "anon8231489123/ShareGPT_Vicuna_unfiltered"
HF_FILE = "ShareGPT_V3_unfiltered_cleaned_split.json"


def normalise(conv: Dict[str, Any]) -> Optional[List[Tuple[str, str]]]:
    """-> [(role, text), ...] strictly alternating user/assistant starting
    with a user turn and ending with an assistant turn, or None."""
    turns: List[Tuple[str, str]] = []
    for t in conv.get("conversations") or []:
        role = ROLE_MAP.get(str(t.get("from", "")).lower())
        text = (t.get("value") or "").strip()
        expected = "user" if len(turns) % 2 == 0 else "assistant"
        if role != expected or not text:
            break  # keep the clean prefix of the conversation
        turns.append((role, text))
    if len(turns) % 2:
        turns.pop()  # trailing user turn without a response
    return turns or None


def build_requests(tokenizer, turns: List[Tuple[str, str]], conv_id: int,
                   max_model_len: int, max_turns: Optional[int],
                   slack: int = 8) -> List[Dict[str, Any]]:
    """One request per (user turn, assistant response) pair. Stops at the
    first turn that would not fit into the model's context window."""
    requests: List[Dict[str, Any]] = []
    messages: List[Dict[str, str]] = []
    for k in range(0, len(turns), 2):
        if max_turns is not None and k // 2 >= max_turns:
            break
        user, assistant = turns[k][1], turns[k + 1][1]
        messages.append({"role": "user", "content": user})
        text = tokenizer.apply_chat_template(messages,
                                             tokenize=False,
                                             add_generation_prompt=True)
        prompt_ids = tokenizer.encode(text, add_special_tokens=False)
        response_ids = tokenizer.encode(assistant, add_special_tokens=False)
        if not response_ids or (len(prompt_ids) + len(response_ids) + slack >
                                max_model_len):
            break
        requests.append({"conv_id": conv_id, "turn": k // 2,
                         "prompt_token_ids": prompt_ids,
                         "response_token_ids": response_ids})
        messages.append({"role": "assistant", "content": assistant})
    return requests


def load_sharegpt(path: Optional[str]) -> List[Dict[str, Any]]:
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=HF_REPO, filename=HF_FILE,
                               repo_type="dataset")
    print(f"Loading {path} ...")
    with open(path) as f:
        return json.load(f)


def build(tokenizer, conversations: List[Dict[str, Any]], num_conversations: int,
          max_model_len: int, max_turns: Optional[int], seed: int
          ) -> List[List[Dict[str, Any]]]:
    rng = random.Random(seed)
    order = list(range(len(conversations)))
    rng.shuffle(order)
    out: List[List[Dict[str, Any]]] = []
    for idx in order:
        turns = normalise(conversations[idx])
        if turns is None:
            continue
        reqs = build_requests(tokenizer, turns, len(out), max_model_len,
                              max_turns)
        if reqs:
            out.append(reqs)
        if len(out) >= num_conversations:
            break
    return out


def write_jsonl(path: str, requests: List[Dict[str, Any]]) -> None:
    with open(path, "w") as f:
        for r in requests:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def describe(name: str, requests: List[Dict[str, Any]]) -> None:
    plen = [len(r["prompt_token_ids"]) for r in requests]
    rlen = [len(r["response_token_ids"]) for r in requests]
    print(f"{name}: {len(requests)} requests, prompt tokens mean "
          f"{statistics.mean(plen):.0f} / median {statistics.median(plen):.0f}"
          f" / max {max(plen)}, response tokens mean "
          f"{statistics.mean(rlen):.0f} / median {statistics.median(rlen):.0f}")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct",
                    help="model whose tokenizer / chat template is used; "
                    "must be the model the simulator server is started with")
    ap.add_argument("--input", default=None, help="ShareGPT json file")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--num-conversations", type=int, default=1000)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-turns", type=int, default=None,
                    help="cap on turns per conversation (default: all)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    convs = build(tokenizer, load_sharegpt(args.input), args.num_conversations,
                  args.max_model_len, args.max_turns, args.seed)
    multi = [r for conv in convs for r in conv]
    single = [conv[0] for conv in convs]

    os.makedirs(args.out_dir, exist_ok=True)
    write_jsonl(os.path.join(args.out_dir, "sharegpt_multi.jsonl"), multi)
    write_jsonl(os.path.join(args.out_dir, "sharegpt_single.jsonl"), single)
    print(f"{len(convs)} conversations, mean "
          f"{len(multi) / max(len(convs), 1):.2f} turns each")
    describe("single-turn", single)
    describe("multi-turn ", multi)


if __name__ == "__main__":
    main()
