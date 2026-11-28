#!/usr/bin/env python3
"""AgentBank -> replayable agent workload (Milestone 3).

AgentBank (Solaris99/AgentBank) holds ReAct-style agent trajectories for 16+
environments (ALFWorld, WebShop, Mind2Web, InterCode-SQL/Bash, HotpotQA, ...):
alternating environment observations ("human") and agent thought + action
("gpt"). Every agent step is one LLM call whose prompt is the whole
trajectory so far, so step k+1 shares a long prefix with step k.

System prompt (an assumption, documented in the report)
  The dataset stores trajectories without the instruction prompt the agent
  ran with. Agent frameworks (AgentBench, ReAct) send the same instruction
  and in-context examples with every call of a task, which is the
  cross-trajectory sharing of agent workloads. We rebuild it per task as a
  fixed instruction plus --icl-examples demonstration trajectories of that
  task, taken from the dataset and excluded from the replay. --icl-examples 0
  sends only the short instruction.

Timing
  Trajectories start as a Poisson process (the client's --rate). Between
  steps the agent waits for the environment: Exponential(--step-delay)
  seconds, stored as "think_mean" on each later step.

Output: data/agentbank.jsonl, see workload_common.py for the format.

    python experiments/build_agentbank_trace.py --num-trajectories 800
"""
import argparse
import os
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from workload_common import describe, write_jsonl  # noqa: E402

HF_REPO = "Solaris99/AgentBank"
DEFAULT_TASKS = ["alfworld", "webshop", "mind2web", "intercode_sql",
                 "intercode_bash", "hotpotqa", "gsm8k", "apps"]
ROLE = {"human": "user", "user": "user", "gpt": "assistant",
        "assistant": "assistant"}

INSTRUCTION = (
    "You are an autonomous agent that solves tasks by interacting with an "
    "environment. At each step, think about the current situation, then "
    "output exactly one action in the format used in the examples. The "
    "environment replies with an observation. Continue until the task is "
    "solved.\n\nEnvironment: {task}\n")


def normalise(conversations) -> Optional[List[Tuple[str, str]]]:
    """-> [(role, text)] alternating user/assistant, starting with the user
    (the task / first observation), ending with an assistant step."""
    turns: List[Tuple[str, str]] = []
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


def system_prompt(tokenizer, task: str, demos: List[List[Tuple[str, str]]],
                  max_demo_tokens: int) -> str:
    text = INSTRUCTION.format(task=task)
    for i, demo in enumerate(demos):
        lines = [f"\nExample {i + 1}:"]
        for role, msg in demo:
            lines.append(("Observation: " if role == "user" else "Agent: ") +
                         msg)
        body = "\n".join(lines)
        ids = tokenizer.encode(body, add_special_tokens=False)
        if len(ids) > max_demo_tokens:
            body = tokenizer.decode(ids[:max_demo_tokens])
        text += body + "\n"
    return text


def build_requests(tokenizer, system: str, turns: List[Tuple[str, str]],
                   conv_id: int, task: str, max_model_len: int,
                   step_delay: float, slack: int = 8) -> List[Dict[str, Any]]:
    """One request per agent step; stops at the first step that does not
    fit the context window."""
    msgs: List[Dict[str, str]] = [{"role": "system", "content": system}]
    out: List[Dict[str, Any]] = []
    for k in range(0, len(turns), 2):
        msgs.append({"role": "user", "content": turns[k][1]})
        text = tokenizer.apply_chat_template(msgs, tokenize=False,
                                             add_generation_prompt=True)
        prompt = tokenizer.encode(text, add_special_tokens=False)
        response = tokenizer.encode(turns[k + 1][1], add_special_tokens=False)
        if not response or len(prompt) + len(response) + slack > max_model_len:
            break
        req = {"conv_id": conv_id, "turn": k // 2, "workload": "agent",
               "task": task, "prompt_token_ids": prompt,
               "response_token_ids": response}
        if k:
            req["think_mean"] = step_delay
        out.append(req)
        msgs.append({"role": "assistant", "content": turns[k + 1][1]})
    return out


def load_task(task: str, raw_dir: str) -> List[Any]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(HF_REPO, f"{task}/train-00000-of-00001.parquet",
                           repo_type="dataset",
                           local_dir=os.path.join(raw_dir, "AgentBank"))
    return pq.read_table(path, columns=["conversations"]).column(
        "conversations").to_pylist()


def build(tokenizer, per_task: Dict[str, List[Any]], num_trajectories: int,
          icl_examples: int, max_demo_tokens: int, max_model_len: int,
          step_delay: float, seed: int) -> List[List[Dict[str, Any]]]:
    rng = random.Random(seed)
    tasks = sorted(per_task)
    quota = {t: num_trajectories // len(tasks) +
             (1 if i < num_trajectories % len(tasks) else 0)
             for i, t in enumerate(tasks)}
    sessions: List[Tuple[str, List[Tuple[str, str]], str]] = []
    for task in tasks:
        rows = [n for n in map(normalise, per_task[task]) if n]
        rng.shuffle(rows)
        demos, pool = rows[:icl_examples], rows[icl_examples:]
        system = system_prompt(tokenizer, task, demos, max_demo_tokens)
        sessions += [(task, turns, system) for turns in pool[:quota[task]]]
    rng.shuffle(sessions)  # interleave tasks in arrival order
    convs = []
    for task, turns, system in sessions:
        reqs = build_requests(tokenizer, system, turns, len(convs), task,
                              max_model_len, step_delay)
        if reqs:
            convs.append(reqs)
    return convs


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    ap.add_argument("--num-trajectories", type=int, default=800)
    ap.add_argument("--icl-examples", type=int, default=2)
    ap.add_argument("--max-demo-tokens", type=int, default=1500,
                    help="cap per in-context example")
    ap.add_argument("--step-delay", type=float, default=1.0,
                    help="mean environment / tool latency between steps (s)")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out", default="data/agentbank.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    per_task = {t: load_task(t, args.raw_dir) for t in args.tasks}
    convs = build(tokenizer, per_task, args.num_trajectories,
                  args.icl_examples, args.max_demo_tokens, args.max_model_len,
                  args.step_delay, args.seed)
    reqs = [r for c in convs for r in c]
    write_jsonl(args.out, reqs)
    describe("agentbank", reqs)


if __name__ == "__main__":
    main()
