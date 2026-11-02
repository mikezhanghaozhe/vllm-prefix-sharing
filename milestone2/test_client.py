import json
from pathlib import Path

import requests


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SERVER = "http://127.0.0.1:8000"

TRACE_PATH = (
    Path(__file__).parent
    / "data"
    / "prepared"
    / "multi_turn.jsonl"
)


# Load the first request from our prepared trace.
with open(TRACE_PATH, encoding="utf-8") as file:
    request = json.loads(file.readline())


# Construct the request body for vLLM.
payload = {
    "model": MODEL,
    "prompt": request["prompt_token_ids"],
    "add_special_tokens": False,
    "max_tokens": len(request["response_token_ids"]) + 1,
    "temperature": 0,
}


# Send the request to our simulator.
response = requests.post(
    f"{SERVER}/v1/completions",
    json=payload,
    timeout=120,
)

print("HTTP status:", response.status_code)

response.raise_for_status()

result = response.json()

generated_text = result["choices"][0]["text"]
expected_text = request["response_text"]

print("Prompt tokens:", len(request["prompt_token_ids"]))
print("Expected response tokens:", len(request["response_token_ids"]))
print("Response matches trace:", generated_text == expected_text)
print("Finish reason:", result["choices"][0]["finish_reason"])