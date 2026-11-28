"""Tag and combine traces into one mixed workload.

    python milestone3/mix.py OUT.json NAME=PATH[:FRACTION] [...] --seed S

Every request id becomes "<NAME>@<old id>" (an existing "<tag>@" is replaced).
Each trace keeps a random FRACTION (default 1) of its whole conversations;
timing is kept, so all traces overlap from t = 0.
"""
import argparse
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", nargs="+", help="NAME=PATH[:FRACTION]")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    model, context, conversations = None, 0, []
    for spec in args.traces:
        name, path = spec.split("=", 1)
        path, _, fraction = path.partition(":")
        trace = json.loads(Path(path).read_text(encoding="utf-8"))
        assert model in (None, trace["model"]), "traces use different models"
        model, context = trace["model"], max(context, trace["context"])
        convs = trace["conversations"]
        convs = rng.sample(convs, round(float(fraction or 1) * len(convs)))
        for conv in convs:
            for turn in conv["turns"]:
                turn["request_id"] = f"{name}@{turn['request_id'].split('@')[-1]}"
        conversations += convs
        print(f"{name}: {len(convs)} conversations, "
              f"{sum(len(c['turns']) for c in convs)} requests")
    turns = [t for c in conversations for t in c["turns"]]
    print(f"total: {len(conversations)} conversations, {len(turns)} requests, "
          f"{sum(len(t['prompt_token_ids']) for t in turns)} prompt tokens")
    args.output.write_text(json.dumps({
        "model": model, "context": context, "seed": args.seed,
        "conversations": conversations}), encoding="utf-8")


if __name__ == "__main__":
    main()
