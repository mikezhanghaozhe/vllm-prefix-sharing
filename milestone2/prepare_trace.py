import json
from itertools import islice
from pathlib import Path

from transformers import AutoTokenizer

from sharegpt_loader import DATA_PATH, load_conversations


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_CONVERSATIONS = 50
MAX_TOTAL_TOKENS = 2048

OUTPUT_DIR = Path(__file__).parent / "data" / "prepared"


def prepare_conversation(conversation_id, messages, tokenizer):
    """Convert each user/assistant pair into tokenized requests."""

    requests = []

    for i in range(0, len(messages), 2):
        # Include all previous messages plus the current user message.
        prompt_messages = messages[:i + 1]

        # The recorded assistant response for this turn.
        response_text = messages[i + 1]["content"]

        # Apply the model's chat template and tokenize the prompt.
        prompt_ids = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
        )

        # Tokenize the recorded response.
        response_ids = tokenizer.encode(
            response_text,
            add_special_tokens=False,
        )

        # Leave room for the simulator's final EOS token.
        if len(prompt_ids) + len(response_ids) + 1 > MAX_TOTAL_TOKENS:
            break

        requests.append({
            "conversation_id": conversation_id,
            "turn_index": i // 2,
            "prompt_token_ids": prompt_ids,
            "response_token_ids": response_ids,
            "response_text": response_text,
        })

    return requests


def save_jsonl(path, requests):
    with open(path, "w", encoding="utf-8") as file:
        for request in requests:
            file.write(json.dumps(request) + "\n")


def main():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    single_turn = []
    multi_turn = []

    conversations = islice(
        load_conversations(DATA_PATH),
        MAX_CONVERSATIONS,
    )

    for conversation_id, messages in conversations:
        requests = prepare_conversation(
            conversation_id,
            messages,
            tokenizer,
        )

        if not requests:
            continue

        single_turn.append(requests[0])
        multi_turn.extend(requests)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    save_jsonl(OUTPUT_DIR / "single_turn.jsonl", single_turn)
    save_jsonl(OUTPUT_DIR / "multi_turn.jsonl", multi_turn)

    print(f"Single-turn requests: {len(single_turn)}")
    print(f"Multi-turn requests: {len(multi_turn)}")

    if multi_turn:
        print(
            "First request prompt tokens:",
            len(multi_turn[0]["prompt_token_ids"]),
        )


if __name__ == "__main__":
    main()