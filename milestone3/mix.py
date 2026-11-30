"""M3 Task 2: merge the Task 1 workload traces into mixed traces.

Each conversation keeps its own timing (arrival_s / think_s) and its
"<workload>-" request IDs, so all workloads share one timeline starting at 0.
API traffic is ~3x the other two combined, so two mixes are built:
- mix_full:     every request of every workload;
- mix_balanced: every 4th API request (same timestamps), so each workload
                contributes a similar number of requests. Thinning keeps the
                shape of API's traffic over time, but fewer requests share each
                prefix (API hit fraction with no eviction: 0.535 -> 0.472).
                The window has no follow-up turns, so there are no conversations
                to keep together. See milestone3/README.md, "Mixing them".

    python milestone3/mix.py runs/m3-task1 runs/m3-task2
"""
import argparse
import json
from pathlib import Path

WORKLOADS = ["chat", "agent", "api"]
API_KEEP_EVERY = 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task1", type=Path, help="Folder with <workload>-trace.json")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    traces = {w: json.loads((args.task1 / f"{w}-trace.json").read_text()) for w in WORKLOADS}
    settings = {k: v for k, v in traces["chat"].items()
                if k not in ("conversations", "workload")}
    for name, api_every in (("mix_full", 1), ("mix_balanced", API_KEEP_EVERY)):
        conversations = []
        for w in WORKLOADS:
            convs = traces[w]["conversations"]
            conversations += convs[::api_every] if w == "api" else convs
        counts = {w: sum(len(c["turns"]) for c in conversations
                         if c["turns"][0]["request_id"].startswith(w + "-"))
                  for w in WORKLOADS}
        print(name, counts)
        (args.output / f"{name}-trace.json").write_text(json.dumps(
            {**settings, "workload": name, "conversations": conversations}))


if __name__ == "__main__":
    main()
