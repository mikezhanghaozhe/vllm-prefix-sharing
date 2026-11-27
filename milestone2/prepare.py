"""Build paired single-turn and multi-turn traces from a ShareGPT JSON file."""

import argparse
import json
import random
from pathlib import Path


def clean_messages(raw_messages):
    roles = {"human": "user", "user": "user", "gpt": "assistant",
             "assistant": "assistant", "system": "system"}
    messages = []
    for raw in raw_messages:
        role = roles.get(raw.get("from"))
        if role == "system" or (role == "assistant" and not messages):
            continue
        expected = "assistant" if len(messages) % 2 else "user"
        value = raw.get("value")
        if role != expected or not isinstance(value, str) or not value.strip():
            return []
        messages.append({"role": role, "content": value})
        if role == "user" and "timestamp" in raw:
            messages[-1]["timestamp"] = raw["timestamp"]
    return messages


def prepare(records, tokenizer, count, seed, rate, context, min_pairs=1,
            think_time=5.0):
    rng = random.Random(seed)
    indices = list(range(len(records)))
    rng.shuffle(indices)
    conversations = []
    context_skips = 0
    for index in indices:
        record = records[index]
        messages = clean_messages(record.get("conversations", []))
        if len(messages) // 2 < min_pairs:
            continue
        chat = [{"role": m["role"], "content": m["content"]} for m in messages]
        turns = []
        for i in range(1, len(messages), 2):
            prompt = tokenizer.apply_chat_template(
                chat[:i], tokenize=True, add_generation_prompt=True)
            response = tokenizer.encode(messages[i]["content"],
                                        add_special_tokens=False)
            if not response:
                break
            if len(prompt) + len(response) > context:
                context_skips += 1
                break
            turns.append({
                "request_id": f"m2-{index}-{len(turns)}",
                "prompt_token_ids": prompt,
                "response_token_ids": response,
            })
            if "timestamp" in messages[i - 1]:
                turns[-1]["arrival_s"] = float(messages[i - 1]["timestamp"])
        else:
            conversations.append({"source_index": index, "source_id": record.get("id"),
                                  "turns": turns})
            if len(conversations) == count:
                break
    if len(conversations) != count:
        raise ValueError(f"Requested {count} conversations, found {len(conversations)} usable")
    all_turns = [turn for conv in conversations for turn in conv["turns"]]
    if any("arrival_s" in turn for turn in all_turns):
        if any("arrival_s" not in turn for turn in all_turns):
            raise ValueError("Each user turn needs a timestamp in seconds")
        origin = min(turn["arrival_s"] for turn in all_turns)
        for turn in all_turns:
            turn["arrival_s"] -= origin
    else:
        start = 0.0
        for conv in conversations:
            start += rng.expovariate(rate)
            conv["turns"][0]["arrival_s"] = start
            for turn in conv["turns"][1:]:
                # User think time after the previous response finishes.
                turn["think_s"] = rng.expovariate(1 / think_time)
    multi = sum(len(row["turns"]) > 1 for row in conversations)
    print(f"Selected {count} conversations, {multi} with follow-ups. "
          f"Skipped {context_skips} conversations over the {context}-token limit.")
    return conversations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sharegpt", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rate", type=float, default=10.0,
                        help="Conversation arrival rate (per second)")
    parser.add_argument("--think-time", type=float, default=5.0,
                        help="Mean user think time in seconds between a response "
                        "and the next turn")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--min-pairs", type=int, default=1)
    args = parser.parse_args()
    if (min(args.count, args.context, args.min_pairs) < 1 or args.rate <= 0
            or args.think_time <= 0):
        parser.error("count, rate, think-time, context and min-pairs must be positive")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    records = json.loads(args.sharegpt.read_text(encoding="utf-8"))
    conversations = prepare(records, tokenizer, args.count, args.seed,
                            args.rate, args.context, args.min_pairs,
                            args.think_time)
    args.output.write_text(json.dumps({
        "model": args.model, "context": args.context, "seed": args.seed,
        "rate": args.rate, "think_time": args.think_time,
        "conversations": conversations,
    }), encoding="utf-8")


if __name__ == "__main__":
    main()
