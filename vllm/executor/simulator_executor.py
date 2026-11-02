"""Trace-driven executor with optional Milestone 2 cache measurements.

Request measurements: VLLM_M2_METRICS_PATH=/path/to/requests.jsonl
Block reuse events:   VLLM_M2_BLOCK_METRICS_PATH=/path/to/blocks.jsonl

The block key identifies the *logical token prefix*, not a physical GPU slot:
physical slots can be recycled after eviction. One block hit is recorded per
reused full prefix block when a request first reaches prefill. A reuse gap is
the elapsed wall-clock time between consecutive observed hits on that block;
the first hit has no such gap because block creation is not instrumented.
"""

import asyncio
import hashlib
import json
import os
import struct
import time
from typing import Dict, List, Set, Tuple

from vllm.executor.executor_base import ExecutorAsyncBase
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.model_executor.layers.sampler import SamplerOutput
from vllm.prompt_adapter.request import PromptAdapterRequest
from vllm.sequence import (CompletionSequenceGroupOutput, ExecuteModelRequest,
                           Logprob, SequenceOutput)
from vllm.simulator import Simulator
from vllm.transformers_utils.tokenizer import get_tokenizer
from vllm.utils import GiB_bytes
from vllm.worker.cache_engine import CacheEngine

logger = init_logger(__name__)


class SimulatorExecutor(ExecutorAsyncBase):
    """Run the real scheduler/cache manager but replay model tokens from a trace."""

    uses_ray: bool = False

    def _init_executor(self) -> None:
        assert self.parallel_config.world_size == 1, (
            "SimulatorExecutor only supports a single simulated GPU.")
        assert not self.scheduler_config.is_multi_step, (
            "SimulatorExecutor does not support multi-step scheduling.")
        assert self.speculative_config is None, (
            "SimulatorExecutor does not support speculative decoding.")

        tokenizer = get_tokenizer(
            self.model_config.tokenizer,
            tokenizer_mode=self.model_config.tokenizer_mode,
            trust_remote_code=self.model_config.trust_remote_code,
            revision=self.model_config.tokenizer_revision)
        self.simulator = Simulator(self.vllm_config.simulator_config,
                                   tokenizer, self.cache_config.block_size)

        # Request and block statistics are in-memory only; output files are
        # appended to, so use separate, initially empty files for each run.
        self._m2_seen_requests: Set[str] = set()
        self._m2_last_block_hit: Dict[str, float] = {}
        self._m2_block_hit_count: Dict[str, int] = {}

    def determine_num_available_blocks(self) -> Tuple[int, int]:
        """Size the simulated KV cache without profiling a real GPU."""
        block_bytes = CacheEngine.get_cache_block_size(self.cache_config,
                                                       self.model_config,
                                                       self.parallel_config)
        kv_cache_bytes = (self.vllm_config.simulator_config.kv_cache_memory_gb
                          * GiB_bytes)
        num_gpu_blocks = int(kv_cache_bytes // block_bytes)
        num_cpu_blocks = int(self.cache_config.swap_space_bytes // block_bytes)
        return num_gpu_blocks, num_cpu_blocks

    def initialize_cache(self, num_gpu_blocks: int,
                         num_cpu_blocks: int) -> None:
        logger.info("Simulated KV cache: # GPU blocks: %d, # CPU blocks: %d",
                    num_gpu_blocks, num_cpu_blocks)

    def _record_m2_metrics(self, metadata) -> None:
        """Record request reuse and one event per cached full prefix block."""
        if not metadata.is_prompt:
            return
        request_id = metadata.request_id
        if request_id in self._m2_seen_requests:
            return
        self._m2_seen_requests.add(request_id)

        request_path = os.environ.get("VLLM_M2_METRICS_PATH")
        block_path = os.environ.get("VLLM_M2_BLOCK_METRICS_PATH")
        if not request_path and not block_path:
            return

        seq_data = next(iter(metadata.seq_data.values()))
        prompt_tokens = seq_data.get_prompt_len()
        block_size = self.cache_config.block_size
        computed_blocks = metadata.computed_block_nums or []
        cached_tokens = min(prompt_tokens, len(computed_blocks) * block_size)

        if request_path:
            request_record = {
                "request_id": request_id,
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "cached_fraction": (cached_tokens / prompt_tokens
                                    if prompt_tokens else 0.0),
            }
            with open(request_path, "a", encoding="utf-8") as file:
                file.write(json.dumps(request_record) + "\n")

        if not block_path or not computed_blocks:
            return

        # computed_block_nums lists physical IDs for a contiguous cached
        # prefix, in prompt order. The corresponding *logical* cache key is a
        # deterministic digest of all token IDs from the start to this block.
        # Hashing the entire prefix, not just block-local tokens, matters:
        # attention KV values depend on the tokens preceding the block.
        prompt_token_ids = seq_data.get_prompt_token_ids()
        num_full_cached_blocks = min(len(computed_blocks),
                                     len(prompt_token_ids) // block_size)
        prefix_digest = hashlib.blake2b(digest_size=16,
                                       person=b"vllm-m2-cache")
        wall_time = time.time()
        monotonic_time = time.monotonic()
        records = []

        for block_index in range(num_full_cached_blocks):
            start = block_index * block_size
            end = start + block_size
            for token_id in prompt_token_ids[start:end]:
                prefix_digest.update(struct.pack("<q", int(token_id)))

            logical_key = prefix_digest.hexdigest()
            previous_hit = self._m2_last_block_hit.get(logical_key)
            reuse_gap_s = (None if previous_hit is None else
                           max(0.0, monotonic_time - previous_hit))

            self._m2_last_block_hit[logical_key] = monotonic_time
            hit_count = self._m2_block_hit_count.get(logical_key, 0) + 1
            self._m2_block_hit_count[logical_key] = hit_count

            records.append({
                "request_id": request_id,
                "block_key": logical_key,
                "block_index": block_index,
                "physical_block_id": int(computed_blocks[block_index]),
                "block_size": block_size,
                "timestamp_s": wall_time,
                "hit_count": hit_count,
                "reuse_gap_s": reuse_gap_s,
            })

        with open(block_path, "a", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record) + "\n")

    def _simulate_step(
            self, execute_model_req: ExecuteModelRequest) -> SamplerOutput:
        # Match the real runner's async callback processing point.
        if execute_model_req.async_callback is not None:
            execute_model_req.async_callback()

        self.simulator.free_requests(execute_model_req.finished_requests_ids)

        outputs: List[CompletionSequenceGroupOutput] = []
        for metadata in execute_model_req.seq_group_metadata_list:
            self._record_m2_metrics(metadata)

            # Preserve vLLM's cached-token accounting for RequestOutput.
            if (metadata.is_prompt and metadata.computed_block_nums
                    and self.model_config.get_sliding_window() is None):
                num_cached_tokens = (len(metadata.computed_block_nums) *
                                     self.cache_config.block_size)
                for seq_data in metadata.seq_data.values():
                    seq_data.update_num_cached_tokens(num_cached_tokens)

            samples: List[SequenceOutput] = []
            # Intermediate prefill chunks do not sample a token.
            if metadata.do_sample:
                for seq_id, seq_data in metadata.seq_data.items():
                    token_id = self.simulator.next_token(
                        metadata.request_id,
                        seq_data.get_prompt_token_ids(),
                        seq_data.get_output_len())
                    samples.append(
                        SequenceOutput(seq_id, token_id,
                                       {token_id: Logprob(logprob=0.0)}))
            outputs.append(CompletionSequenceGroupOutput(samples, None))
        return SamplerOutput(outputs=outputs)

    def execute_model(
            self,
            execute_model_req: ExecuteModelRequest) -> List[SamplerOutput]:
        output = self._simulate_step(execute_model_req)
        latency = self.simulator.step_latency(execute_model_req)
        if latency > 0:
            time.sleep(latency)
        return [output]

    async def execute_model_async(
            self,
            execute_model_req: ExecuteModelRequest) -> List[SamplerOutput]:
        output = self._simulate_step(execute_model_req)
        latency = self.simulator.step_latency(execute_model_req)
        if latency > 0:
            await asyncio.sleep(latency)
        return [output]

    def add_lora(self, lora_request: LoRARequest) -> bool:
        raise NotImplementedError("LoRA is not supported by the simulator.")

    def remove_lora(self, lora_id: int) -> bool:
        raise NotImplementedError("LoRA is not supported by the simulator.")

    def pin_lora(self, lora_id: int) -> bool:
        raise NotImplementedError("LoRA is not supported by the simulator.")

    def list_loras(self) -> Set[int]:
        return set()

    def add_prompt_adapter(
            self, prompt_adapter_request: PromptAdapterRequest) -> bool:
        raise NotImplementedError(
            "Prompt adapters are not supported by the simulator.")

    def remove_prompt_adapter(self, lora_id: int) -> bool:
        raise NotImplementedError(
            "Prompt adapters are not supported by the simulator.")

    def pin_prompt_adapter(self, lora_id: int) -> bool:
        raise NotImplementedError(
            "Prompt adapters are not supported by the simulator.")

    def list_prompt_adapters(self) -> Set[int]:
        return set()

    def check_health(self) -> None:
        # The simulator has no remote workers that can fail.
        return
