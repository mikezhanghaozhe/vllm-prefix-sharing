"""Build paired single-turn and multi-turn traces from a ShareGPT JSON file.

What it does:
- Cleans each conversation: unifies role names to user/assistant,
  drops system messages, and rejects conversations that don't alternate.
- Builds one request per assistant reply. Each prompt contains the whole history.
- Tokenizes prompts and responses once, offline.
- Gives every turn a sending time if it doesn't already have one (Poisson).
- Records the settings (model, context, seed, rates) in the output.

Input: ShareGPT_V3_unfiltered_cleaned_split.json. The dataset card
(huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered)(94,145 records):
    [{"id": "QWJhYvA_0",
      "conversations": [{"from": "human", "value": "Summarize the main ..."},
                        {"from": "gpt", "value": "Here are the main ..."},
                        ...]},
     ...]
"from" values in the file: gpt, human, system, chatgpt, bing, bard, user.

Output (the trace that run.py replays):
    {"model": "Qwen/Qwen2.5-0.5B-Instruct", "context": 8192, "seed": 42,
     "start_rate": 2.0, "think_rate": 0.2,
     "conversations": [
        {"source_index": 32917, "source_id": "RwNX5pB_0",
         "turns": [{"request_id": "m2-32917-0",
                    "prompt_token_ids": [151644, 8948, 198, ...],
                    "response_token_ids": [24973, 458, ...],
                    "arrival_s": 2.99},
                   {"request_id": "m2-32917-1",
                    "prompt_token_ids": [151644, 8948, 198, ...],
                    "response_token_ids": [39814, 0, ...],
                    "think_s": 8.23},
                   ...]},
        ...]}
request_id is "m2-<source_index>-<turn>": source_index is the record's
position in the input file. run.py sends it as X-Request-Id, and vLLM
turns it into "cmpl-m2-32917-0-0".
"""

import argparse
import json
import random
from pathlib import Path


def clean_messages(raw_messages):
    """Cleans each conversation and unifies the role.

    Returns messages in the format apply_chat_template expects, alternating
    user/assistant and starting with user, or [] if the record is invalid:
        [{"role": "user", "content": "Summarize the main ..."},
         {"role": "assistant", "content": "Here are the main ..."}, ...]
    """
    # Role Lookup table.
    roles = {"human": "user", "user": "user", "gpt": "assistant",
             "chatgpt": "assistant", "bing": "assistant", "bard": "assistant",
             "assistant": "assistant", "system": "system"}
    
    messages = []
    for raw in raw_messages:
        # Check if message's role is correct.
        # Must alternate as expected:
        # user -> assistant -> user -> ...
        role = roles.get(raw.get("from"))

        # As mentioned in the slide, we 
        # "remove all 'system' messages": for example ShareGPT's 
        # "This conversation is shared from ChatHub".
        if role == "system" or (role == "assistant" and not messages):
            continue

        expected = "assistant" if len(messages) % 2 else "user"
        value = raw.get("value")
        # Wrong order or empty message is rejected.
        if role != expected or not isinstance(value, str) or not value.strip():
            return []

        # Add the cleaned role 
        messages.append({"role": role, "content": value})
        if role == "user" and "timestamp" in raw:
            messages[-1]["timestamp"] = raw["timestamp"]
    return messages


def prepare(records, tokenizer, count, seed, start_rate, think_rate, context):
    """Pick `count` random conversations and turn each into timed requests.

    Each assistant reply becomes one turn:
        prompt   = chat template applied to every message before the reply
        response = the reply's token IDs

    A turn that would exceed `context` ends the conversation there.

    Sending times if not already included (both Poisson):
        first turn ("arrival_s") = previous conversation's start + exponential gap at start_rate
        follow-up  ("think_s")   = previous answer received + exponential gap at think_rate

    Returns the "conversations" list shown in the module docstring.
    """
    # Sample conversations to use.
    rng = random.Random(seed)
    indices = list(range(len(records)))
    rng.shuffle(indices)

    conversations = [] # Output of prepare
    context_cuts = 0 # Number of conversations cut short at the context limit
    invalid_skips = 0 # Number of conversations skipped as it is invalid.

    # Go through all sampled records.
    for index in indices:
        record = records[index]

        # Skip invalid conversations and those without a user-assistant pair.
        messages = clean_messages(record.get("conversations", []))
        if len(messages) < 2:
            invalid_skips += 1
            continue

        chat = [{"role": m["role"], "content": m["content"]} for m in messages]
        turns = []

        # Go through all turns in one record
        for i in range(1, len(messages), 2):
            # History before reply i, as token IDs, ending with the assistant
            # header (huggingface.co/docs/transformers/v4.47.1/en/chat_templating).
            prompt = tokenizer.apply_chat_template(
                chat[:i], tokenize=True, add_generation_prompt=True)
            response = tokenizer.encode(messages[i]["content"],
                                        add_special_tokens=False)
            if not response:
                print("Response encoding failed")
                break

            if len(prompt) + len(response) > context:
                context_cuts += 1
                break

            turns.append({
                "request_id": f"m2-{index}-{len(turns)}",
                "prompt_token_ids": prompt,
                "response_token_ids": response,
            })
            # Add timestamp if exists
            if "timestamp" in messages[i - 1]:
                turns[-1]["arrival_s"] = float(messages[i - 1]["timestamp"])
        # Keep the turns that fit.
        if turns:
            conversations.append({"source_index": index, "source_id": record.get("id"),
                                  "turns": turns})

        # Break if we get enough samples
        if len(conversations) == count:
            break

    # Check if we get enough samples.
    if len(conversations) != count:
        raise ValueError(f"Requested {count} conversations, found {len(conversations)} usable")

    # Check if all turns have timestamps.
    all_turns = [turn for conv in conversations for turn in conv["turns"]]
    if any("arrival_s" in turn for turn in all_turns):
        # If some have a timestamp while other don't, 
        # it does not make sense to mix them up: we raise an error.
        if any("arrival_s" not in turn for turn in all_turns):
            raise ValueError("Each user turn needs a timestamp in seconds")

        # We shift all times by the earliest arrival times.
        origin = min(turn["arrival_s"] for turn in all_turns)
        for turn in all_turns:
            turn["arrival_s"] -= origin
    # If all turns don't have timestamp, we use poisson distr to 
    # assign a starting time (first turn) and thinking times in between (follow up turns)
    else:
        start = 0.0
        for conv in conversations:
            start += rng.expovariate(start_rate)
            conv["turns"][0]["arrival_s"] = start
            for turn in conv["turns"][1:]:
                # User think time after the previous response finishes.
                turn["think_s"] = rng.expovariate(think_rate)
                
    multi = sum(len(row["turns"]) > 1 for row in conversations)
    print(f"Selected {count} conversations, {multi} with follow-ups. "
          f"Cut {context_cuts} conversations at the {context}-token limit. "
          f"Skipped {invalid_skips} invalid conversations.")
    return conversations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sharegpt", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-rate", type=float, default=2.0,
                        help="Poisson rate of new conversations (per second)")
    parser.add_argument("--think-rate", type=float, default=0.2,
                        help="Poisson rate of a user's follow-up after an answer (per second)")
    parser.add_argument("--context", type=int, default=8192)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    records = json.loads(args.sharegpt.read_text(encoding="utf-8"))
    conversations = prepare(records, tokenizer, args.count, args.seed,
                            args.start_rate, args.think_rate, args.context)
    args.output.write_text(json.dumps({
        "model": args.model, "context": args.context, "seed": args.seed,
        "start_rate": args.start_rate, "think_rate": args.think_rate,
        "conversations": conversations,
    }), encoding="utf-8")


if __name__ == "__main__":
    main()
