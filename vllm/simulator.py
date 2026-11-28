"""Trace-driven simulator that stands in for model execution.

The engine (scheduler, block manager, prefix caching, continuous batching)
runs unchanged. Only the forward pass is replaced: instead of running the
model, the next token of each sequence is read from a pre-collected trace of
prompts and responses. In other words, we already know the responses, and the
simulator plays the GPU workers that "generate" them.

Trace format: one JSON object per line, one of
    {"request_id": "<engine ID>", "prompt_token_ids": [...],
     "response_token_ids": [...]}
    {"prompt": "<text>", "response": "<text>"}
    {"messages": [{"role": "user", "content": "..."}], "response": "<text>"}

Every request is identified by the ID the vLLM engine gives it, e.g.
"cmpl-<X-Request-Id>-0" for /v1/completions.

- First output token (a new request): find its response in the trace.
  1. By request ID: an entry whose "request_id" is the engine's ID. Its
     prompt must match the request's. milestone2/run.py writes these.
  2. Otherwise by prompt: "prompt" entries match /v1/completions requests and
     "messages" entries match /v1/chat/completions requests, tokenized the way
     those endpoints tokenize them. Entries with the same prompt are handed
     out in trace order, so identical prompts with different responses could
     swap; request IDs avoid that.
  3. Otherwise the request isn't in the trace: an empty response, so it
     finishes right away.
- Later tokens (a request in progress): read the response matched above,
  stored under the engine's request ID until the request finishes.

Constraint (strong coupling with vLLM's naming): the simulator only ever sees
the engine's request ID, never the client's. vLLM's HTTP server builds it from
the client's X-Request-Id header, so a trace "request_id" must be that engine
ID, computed in advance by the client:
    /v1/completions:      "cmpl-<X-Request-Id>-<prompt index>", e.g.
                          X-Request-Id "m2-394-0" -> "cmpl-m2-394-0-0"
                          (entrypoints/openai/serving_completion.py)
    /v1/chat/completions: "chatcmpl-<X-Request-Id>"
                          (entrypoints/openai/serving_chat.py)
This holds for the pinned vLLM commit (94d545a). milestone2/run.py applies the
completions rule when it writes the trace. If the rule (or the client's IDs)
changed, ID lookups would miss: those requests would fall back to prompt
matching or get an empty response, which run.py's replay check reports as an
error.
"""
import json
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

from vllm.logger import init_logger
from vllm.transformers_utils.tokenizer import AnyTokenizer

logger = init_logger(__name__)


class Simulator:

    def __init__(self, trace_path: Optional[str],
                 tokenizer: AnyTokenizer) -> None:
        self.tokenizer = tokenizer

        # Lookup 1 for a new request. Trace entries with a request ID:
        # request ID -> (prompt token ids, response token ids).
        # Example: {"cmpl-m2-394-0-0": ((151644, 8948, ...), [95456, 0, ...])}
        self._by_request_id: Dict[str, Tuple[Tuple[int, ...], List[int]]] = {}

        # Lookup 2 for a new request. Trace entries without one:
        # prompt token ids -> responses of all entries with that prompt, in
        # trace order (a deque, because a prompt can appear more than once).
        # Example (illustrative ids): "hello" twice and "Tell me a joke." once
        #   {(2, 42891): deque([[13, 1437], [6, 7, 8]]),
        #    (2, 16215, 162, 10, 8018, 4): deque([[2612, 222, 5]])}
        self._trace: Dict[Tuple[int, ...], Deque[List[int]]] = {}

        # Requests in progress: engine request ID -> the response matched on
        # its first token, kept until the request finishes.
        # Example after two "hello" requests: {"cmpl-1a2b-0": [13, 1437],
        # "cmpl-3c4d-0": [6, 7, 8]}, and _trace[(2, 42891)] is now empty.
        self._responses: Dict[str, List[int]] = {}

        if trace_path is not None:
            with open(trace_path) as f:
                for line in f:
                    if line.strip():
                        self.add_trace_entry(json.loads(line))

    def add_trace_entry(self, entry: dict) -> None:
        """Store one trace entry under its request ID, or else its prompt."""
        if "request_id" in entry:
            request_id = entry["request_id"]
            if request_id in self._by_request_id:
                raise ValueError(f"Duplicate trace request ID: {request_id}")
            self._by_request_id[request_id] = (
                tuple(entry["prompt_token_ids"]), entry["response_token_ids"])
            return

        if "messages" in entry:
            # /v1/chat/completions renders the chat template, then tokenizes
            # without adding special tokens again.
            text = self.tokenizer.apply_chat_template(
                entry["messages"], tokenize=False, add_generation_prompt=True)
            prompt = self.tokenizer.encode(text, add_special_tokens=False)
        else:
            # /v1/completions adds special tokens (e.g. BOS) by default.
            prompt = self.tokenizer.encode(entry["prompt"])
        response = self.tokenizer.encode(entry["response"],
                                         add_special_tokens=False)
        self._trace.setdefault(tuple(prompt), deque()).append(response)

    def next_token(self, request_id: str, prompt_token_ids: List[int],
                   num_output_tokens: int) -> int:
        """Token generated after `num_output_tokens` tokens; EOS once the
        response is exhausted, so the request finishes like a real one."""
        # A request in progress already has its response.
        response = self._responses.get(request_id)

        # A new request (first output token): find its response in the trace.
        if response is None:
            indexed = self._by_request_id.pop(request_id, None)
            if indexed is not None:
                # 1. By request ID; the prompt must be the one in the trace.
                prompt, response = indexed
                if prompt != tuple(prompt_token_ids):
                    raise ValueError(
                        f"Trace prompt mismatch for {request_id}")
            else:
                # 2. By prompt, in trace order.
                responses = self._trace.get(tuple(prompt_token_ids))
                if responses:
                    response = responses.popleft()
                else:
                    # 3. Not in the trace: finish right away.
                    logger.warning(
                        "Simulator: request %s is not in the trace.",
                        request_id)
                    response = []
            self._responses[request_id] = response

        if num_output_tokens < len(response):
            return response[num_output_tokens]
        return self.tokenizer.eos_token_id

    def free_requests(self, request_ids: List[str]) -> None:
        for request_id in request_ids:
            self._responses.pop(request_id, None)
