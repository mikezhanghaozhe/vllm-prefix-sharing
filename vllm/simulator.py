"""Trace-driven simulator that stands in for model execution.

The engine (scheduler, block manager, prefix caching, continuous batching)
runs unchanged. Only the forward pass is replaced: instead of running the
model, the next token of each sequence is read from a pre-collected trace of
prompts and responses.

Trace format: one JSON object per line, with one of these prompt fields
    {"prompt": "<text>", "response": "<text>"}
    {"messages": [{"role": "user", "content": "..."}], "response": "<text>"}
    {"prompt_token_ids": [...], "response_token_ids": [...]}
"prompt" entries match requests to /v1/completions, "messages" entries match
requests to /v1/chat/completions (the chat template is applied the same way
the server applies it).

M2: entries may also carry "conv_id" and "turn". They are remembered with the
response (see get_meta) so the prefix tracker can attribute every request and
every block hit to a conversation.
"""
import json
import time
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

from vllm.config import SimulatorConfig
from vllm.logger import init_logger
from vllm.sequence import ExecuteModelRequest
from vllm.transformers_utils.tokenizer import AnyTokenizer

logger = init_logger(__name__)

# "workload" (M3) tags the entry with its workload type.
_META_KEYS = ("conv_id", "turn", "workload")


class _Response(list):
    """A list of token ids that also carries the trace entry's metadata."""
    meta: Optional[dict] = None


class Simulator:

    def __init__(self, simulator_config: SimulatorConfig,
                 tokenizer: AnyTokenizer, block_size: int) -> None:
        self.config = simulator_config
        self.tokenizer = tokenizer
        self.block_size = block_size

        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        self.eos_token_id = eos_token_id if eos_token_id is not None else 0
        # Token used for requests that are not in the trace.
        filler = tokenizer.encode(" the", add_special_tokens=False)
        self.filler_token_id = filler[-1] if filler else self.eos_token_id

        # Responses keyed by prompt token ids, with a decoded-text key as a
        # fallback for tokenization differences (e.g. a duplicated BOS).
        # Identical prompts are queued and handed out in trace order.
        self._by_tokens: Dict[Tuple[int, ...], Deque[List[int]]] = {}
        self._by_text: Dict[str, Deque[List[int]]] = {}
        # request_id -> response token ids assigned to that request.
        self._responses: Dict[str, List[int]] = {}
        # request_id -> metadata (conv_id, turn) of the matched trace entry.
        self._meta: Dict[str, dict] = {}

        self.num_trace_entries = 0
        self.num_matched = 0
        self.num_unmatched = 0

        if simulator_config.trace_path is not None:
            self.load_trace(simulator_config.trace_path)

    # ---------------------------------------------------------------- trace

    def load_trace(self, path: str) -> None:
        start = time.time()
        # One int object per token id instead of one per occurrence keeps
        # long agent / coding traces (tens of millions of tokens) in memory.
        intern: Dict[int, int] = {}
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    entry = json.loads(line)
                    for key in ("prompt_token_ids", "response_token_ids"):
                        if key in entry:
                            entry[key] = [intern.setdefault(t, t)
                                          for t in entry[key]]
                    self.add_trace_entry(entry)
        logger.info("Simulator loaded %d trace entries from %s in %.2fs",
                    self.num_trace_entries, path,
                    time.time() - start)

    def add_trace_entry(self, entry: dict) -> None:
        if "response_token_ids" in entry:
            tokens = list(entry["response_token_ids"])
        else:
            tokens = self.tokenizer.encode(entry["response"],
                                           add_special_tokens=False)
        response = _Response(tokens)
        response.meta = {k: entry[k] for k in _META_KEYS if k in entry}

        prompt_variants: List[List[int]] = []
        if "prompt_token_ids" in entry:
            prompt_variants.append(list(entry["prompt_token_ids"]))
        elif "messages" in entry:
            # Same as the chat endpoint: render the template, then tokenize
            # without adding special tokens again.
            text = self.tokenizer.apply_chat_template(
                entry["messages"], tokenize=False, add_generation_prompt=True)
            prompt_variants.append(
                self.tokenizer.encode(text, add_special_tokens=False))
        elif "prompt" in entry:
            # Completions endpoint adds special tokens by default; also accept
            # clients that disable it.
            prompt_variants.append(self.tokenizer.encode(entry["prompt"]))
            prompt_variants.append(
                self.tokenizer.encode(entry["prompt"],
                                      add_special_tokens=False))
        else:
            raise ValueError("Trace entry needs 'prompt', 'messages' or "
                             f"'prompt_token_ids': {entry}")

        # All keys of one prompt share a queue so each response is handed
        # out only once.
        keys = [tuple(ids) for ids in prompt_variants]
        queue = next((self._by_tokens[k] for k in keys if k in self._by_tokens),
                     None)
        if queue is None:
            queue = deque()
        for key in keys:
            self._by_tokens[key] = queue
        # The decoded-text fallback covers tokenization differences of text
        # entries. Token-id entries are sent as exactly those ids, so long
        # ones (M3 agent / coding traces) skip the costly decode.
        if "prompt_token_ids" not in entry or len(prompt_variants[0]) <= 4096:
            self._by_text.setdefault(self._text_key(prompt_variants[0]),
                                     queue)
        queue.append(response)
        self.num_trace_entries += 1

    def _text_key(self, token_ids: List[int]) -> str:
        return self.tokenizer.decode(token_ids,
                                     skip_special_tokens=True).strip()

    # ------------------------------------------------------------- requests

    def _lookup(self, prompt_token_ids: List[int]) -> Optional[List[int]]:
        queue = self._by_tokens.get(tuple(prompt_token_ids))
        if not queue:
            queue = self._by_text.get(self._text_key(prompt_token_ids))
        if not queue:
            return None
        # Keep the last response so repeated prompts still match.
        return queue.popleft() if len(queue) > 1 else queue[0]

    def get_response(self, request_id: str,
                     prompt_token_ids: List[int]) -> List[int]:
        """Response token ids for a request, assigned on first use."""
        response = self._responses.get(request_id)
        if response is None:
            response = self._lookup(prompt_token_ids)
            if response is None:
                self.num_unmatched += 1
                if self.config.trace_path is not None:
                    logger.warning(
                        "Simulator: request %s is not in the trace, "
                        "generating %d filler tokens.", request_id,
                        self.config.default_output_len)
                response = _Response([self.filler_token_id] *
                                     self.config.default_output_len)
            else:
                self.num_matched += 1
            self._responses[request_id] = response
            self._meta[request_id] = getattr(response, "meta", None) or {}
        return response

    def get_meta(self, request_id: str) -> dict:
        """Trace metadata (conv_id, turn) of the entry matched to a request."""
        return self._meta.get(request_id, {})

    def next_token(self, request_id: str, prompt_token_ids: List[int],
                   num_output_tokens: int) -> int:
        """Token generated after `num_output_tokens` tokens; EOS once the
        response is exhausted, so the request finishes like a real one."""
        response = self.get_response(request_id, prompt_token_ids)
        if num_output_tokens < len(response):
            return response[num_output_tokens]
        return self.eos_token_id

    def free_requests(self, request_ids: List[str]) -> None:
        for request_id in request_ids:
            self._responses.pop(request_id, None)
            self._meta.pop(request_id, None)

    # -------------------------------------------------------------- latency

    def step_latency(self, execute_model_req: ExecuteModelRequest) -> float:
        """Simulated duration of one engine step. Prefill tokens served from
        the prefix cache are free."""
        num_uncached_prefill_tokens = 0
        num_decode_seqs = 0
        for metadata in execute_model_req.seq_group_metadata_list:
            if metadata.is_prompt:
                chunk = metadata.token_chunk_size or 0
                seq_data = next(iter(metadata.seq_data.values()))
                num_computed = seq_data.get_num_computed_tokens()
                num_cached = (len(metadata.computed_block_nums or []) *
                              self.block_size)
                cached_in_chunk = min(chunk, max(0, num_cached - num_computed))
                num_uncached_prefill_tokens += chunk - cached_in_chunk
            else:
                num_decode_seqs += len(metadata.seq_data)
        return (self.config.step_time +
                self.config.prefill_time_per_token *
                num_uncached_prefill_tokens +
                self.config.decode_time_per_seq * num_decode_seqs)
