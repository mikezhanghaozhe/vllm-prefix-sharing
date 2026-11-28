"""Trace-driven simulator that stands in for model execution.

The engine (scheduler, block manager, prefix caching, continuous batching)
runs unchanged. Only the forward pass is replaced: instead of running the
model, the next token of each sequence is read from a pre-collected trace of
prompts and responses. 

In other words, we already know the responses, and 
this simulator pretends as workers (GPUs) to output the "responses".

Trace format: one JSON object per line, either
    {"prompt": "<text>", "response": "<text>"}
    {"messages": [{"role": "user", "content": "..."}], "response": "<text>"}
    {"prompt_token_ids": [...], "response_token_ids": [...]}
    {"request_id": "<engine ID>", "prompt_token_ids": [...],
     "response_token_ids": [...]}
"prompt" entries match requests to /v1/completions and "messages" entries
match requests to /v1/chat/completions. "prompt_token_ids" entries match
/v1/completions requests whose prompt is that token-ID list. Prompts are
tokenized the same way those endpoints tokenize them, so a request matches its
entry exactly.

An entry with a "request_id" is matched by that ID only, and its prompt must
equal the request's. Use it when the same prompt appears more than once with
different responses: matching by prompt hands those out in trace order, so a
request could get another request's response. The ID is the one the engine
sees, e.g. "cmpl-<X-Request-Id>-0" for /v1/completions.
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

        # Prompt token ids -> responses of all trace entries with that
        # prompt, handed out in trace order.
        # Used for a request's first token, before the simulator has
        # generated the request ID and associated it with response.
        # We use Deque because there might be duplicated prompt.
        # Example (token ids are illustrative): a trace with "hello" twice
        # and "Tell me a joke." once gives
        #   {(2, 42891): deque([[13, 1437], [6, 7, 8]]),
        #    (2, 16215, 162, 10, 8018, 4): deque([[2612, 222, 5]])}
        self._trace: Dict[Tuple[int, ...], Deque[List[int]]] = {}

        # request_id -> response token ids assigned to that request.
        # Used for the later tokens, and kept until the request finishes.
        # Example: after two "hello" requests arrive,
        #   {"cmpl-1a2b-0": [13, 1437], "cmpl-3c4d-0": [6, 7, 8]}
        # and _trace[(2, 42891)] is now empty.
        self._responses: Dict[str, List[int]] = {}

        # request_id -> (prompt token ids, response token ids) for entries
        # that carry a "request_id". Checked before _trace, so a request gets
        # its own response even if another entry has the same prompt.
        # Example: {"cmpl-m2-394-0-0": ((151644, 8948, ...), [95456, 0, ...])}
        self._by_request_id: Dict[str, Tuple[Tuple[int, ...], List[int]]] = {}

        if trace_path is not None:
            # json makes a new int object for every token; share one per
            # token ID so long agent / coding traces fit in memory.
            intern: Dict[int, int] = {}
            with open(trace_path) as f:
                for line in f:
                    if line.strip():
                        entry = json.loads(line)
                        for key in ("prompt_token_ids", "response_token_ids"):
                            if key in entry:
                                entry[key] = [intern.setdefault(t, t)
                                              for t in entry[key]]
                        self.add_trace_entry(entry)

    
    def add_trace_entry(self, entry: dict) -> None:
        """Load the provided response in memory. Initially, all responses are associated with
        the prompt token tuple. self._responses are gradually filled outside later."""
        if "request_id" in entry:
            request_id = entry["request_id"]
            if request_id in self._by_request_id:
                raise ValueError(f"Duplicate trace request ID: {request_id}")
            self._by_request_id[request_id] = (
                tuple(entry["prompt_token_ids"]), entry["response_token_ids"])
            return
        if "prompt_token_ids" in entry:
            # Already tokenized; vLLM uses a token-ID prompt as is.
            self._trace.setdefault(tuple(entry["prompt_token_ids"]),
                                   deque()).append(entry["response_token_ids"])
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
        response = self._responses.get(request_id)

        # Case for first output token.
        # When simulating the first output token, the request_id has not been
        # assigned to response. This step associates the request_id with the response.
        if response is None:
            indexed = self._by_request_id.pop(request_id, None)
            if indexed is not None:
                # Matched by ID: the prompt must be the one in the trace.
                prompt, response = indexed
                if prompt != tuple(prompt_token_ids):
                    raise ValueError(
                        f"Trace prompt mismatch for {request_id}")
            else:
                # No ID entry: hand out this prompt's responses in trace order.
                responses = self._trace.get(tuple(prompt_token_ids))
                if responses:
                    response = responses.popleft()
                else:
                    logger.warning(
                        "Simulator: request %s is not in the trace.",
                        request_id)
                    response = []
            self._responses[request_id] = response

        # If we reach the end of the response, return EOS.
        if num_output_tokens < len(response):
            return response[num_output_tokens]
        return self.tokenizer.eos_token_id

    def free_requests(self, request_ids: List[str]) -> None:
        for request_id in request_ids:
            self._responses.pop(request_id, None)
