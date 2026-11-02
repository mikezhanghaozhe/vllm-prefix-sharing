from pathlib import Path
from itertools import islice

import ijson


DATA_PATH = Path(__file__).parent / "data" / "sharegpt.json"


def load_conversations(path):
    """Read valid ShareGPT conversations one at a time."""

    with open(path, "rb") as file:
        for conversation in ijson.items(file, "item"):
            messages = []

            for turn in conversation["conversations"]:
                role = {
                    "human": "user",
                    "gpt": "assistant",
                }.get(turn.get("from"))

                content = turn.get("value")

                # Keep only valid alternating user/assistant turns.
                expected = "user" if len(messages) % 2 == 0 else "assistant"

                if role != expected or not isinstance(content, str):
                    break

                messages.append({
                    "role": role,
                    "content": content,
                })

            # Remove an unmatched final user message.
            if len(messages) % 2 == 1:
                messages.pop()

            if len(messages) >= 2:
                yield conversation["id"], messages


def build_requests(path, multi_turn=False):
    """Convert conversations into model requests."""

    for conversation_id, messages in load_conversations(path):

        for i in range(0, len(messages), 2):
            yield {
                "conversation_id": conversation_id,
                "turn_index": i // 2,
                "messages": messages[:i + 1],
                "response": messages[i + 1]["content"],
            }

            if not multi_turn:
                break


if __name__ == "__main__":
    for mode in (False, True):
        print(f"\nMulti-turn mode: {mode}")

        requests = build_requests(DATA_PATH, multi_turn=mode)

        for request in islice(requests, 3):
            print({
                "conversation_id": request["conversation_id"],
                "turn_index": request["turn_index"],
                "prompt_messages": len(request["messages"]),
                "response_characters": len(request["response"]),
            })