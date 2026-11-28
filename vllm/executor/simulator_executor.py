import asyncio
import time
from typing import List, Set, Tuple

from vllm.config import SimulatorConfig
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
from vllm.worker.worker import raise_if_cache_size_invalid

logger = init_logger(__name__)


def step_latency(execute_model_req: ExecuteModelRequest,
                 config: SimulatorConfig, block_size: int) -> float:
    """Simulated duration of one engine step (see SimulatorConfig). Prompt
    tokens served from the prefix cache are free; with chunked prefill only
    the part of this chunk that is not cached counts."""
    num_computed_prefill_tokens = 0
    num_decode_seqs = 0
    for metadata in execute_model_req.seq_group_metadata_list:
        if metadata.is_prompt:
            chunk = metadata.token_chunk_size or 0
            seq_data = next(iter(metadata.seq_data.values()))
            done = seq_data.get_num_computed_tokens()
            cached = len(metadata.computed_block_nums or []) * block_size
            cached_in_chunk = min(chunk, max(0, cached - done))
            num_computed_prefill_tokens += chunk - cached_in_chunk
        else:
            num_decode_seqs += len(metadata.seq_data)
    return (config.step_time +
            config.prefill_time_per_token * num_computed_prefill_tokens +
            config.decode_time_per_seq * num_decode_seqs)


class SimulatorExecutor(ExecutorAsyncBase):
    """Executor that skips model execution and returns tokens from the
    Simulator. Everything above the executor (scheduler, block manager,
    prefix caching, output processing) runs as it would on a GPU."""

    uses_ray: bool = False # We don't use ray framework.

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
        self.simulator = Simulator(self.vllm_config.simulator_config.trace_path,
                                   tokenizer)

    def determine_num_available_blocks(self) -> Tuple[int, int]:
        """Size the KV cache from the simulated memory instead of profiling a
        GPU."""
        block_bytes = CacheEngine.get_cache_block_size(self.cache_config,
                                                       self.model_config,
                                                       self.parallel_config)
        kv_cache_bytes = (self.vllm_config.simulator_config.kv_cache_memory_gb
                          * GiB_bytes)
        num_gpu_blocks = int(kv_cache_bytes // block_bytes)
        num_cpu_blocks = int(self.cache_config.swap_space_bytes //
                             block_bytes)
        return num_gpu_blocks, num_cpu_blocks

    def initialize_cache(self, num_gpu_blocks: int,
                         num_cpu_blocks: int) -> None:
        # Same check as Worker.initialize_cache: refuse a KV cache that cannot
        # hold one max-length sequence.
        raise_if_cache_size_invalid(num_gpu_blocks,
                                    self.cache_config.block_size,
                                    self.cache_config.is_attention_free,
                                    self.model_config.max_model_len)
        logger.info("Simulated KV cache: # GPU blocks: %d, # CPU blocks: %d",
                    num_gpu_blocks, num_cpu_blocks)

    def execute_model(
            self,
            execute_model_req: ExecuteModelRequest) -> List[SamplerOutput]:
        output = self._simulate_step(execute_model_req)
        latency = self._latency(execute_model_req)
        if latency > 0:
            time.sleep(latency)
        return output

    async def execute_model_async(
            self,
            execute_model_req: ExecuteModelRequest) -> List[SamplerOutput]:
        output = self._simulate_step(execute_model_req)
        latency = self._latency(execute_model_req)
        if latency > 0:
            # Let the server keep accepting requests while the "GPU" works.
            await asyncio.sleep(latency)
        return output

    def _latency(self, execute_model_req: ExecuteModelRequest) -> float:
        return step_latency(execute_model_req,
                            self.vllm_config.simulator_config,
                            self.cache_config.block_size)

    def _simulate_step(
            self,
            execute_model_req: ExecuteModelRequest) -> List[SamplerOutput]:
        # Record prefix cache hits the way ModelRunner does while preparing
        # its inputs (_compute_for_prefix_cache_hit), so RequestOutput
        # reports them.
        for metadata in execute_model_req.seq_group_metadata_list:
            if (metadata.is_prompt and metadata.computed_block_nums
                    and self.model_config.get_sliding_window() is None):
                num_cached_tokens = (len(metadata.computed_block_nums) *
                                     self.cache_config.block_size)
                for seq_data in metadata.seq_data.values():
                    seq_data.update_num_cached_tokens(num_cached_tokens)

        # ModelRunner processes the previous step's outputs after the forward
        # pass and before sampling; do it at the same point.
        if execute_model_req.async_callback is not None:
            execute_model_req.async_callback()

        self.simulator.free_requests(execute_model_req.finished_requests_ids)

        outputs: List[CompletionSequenceGroupOutput] = []
        for metadata in execute_model_req.seq_group_metadata_list:
            samples: List[SequenceOutput] = []
            # Intermediate prefill chunks do not sample a token.
            if metadata.do_sample:
                for seq_id, seq_data in metadata.seq_data.items():
                    token_id = self.simulator.next_token(
                        metadata.request_id, seq_data.get_prompt_token_ids(),
                        seq_data.get_output_len())
                    samples.append(
                        SequenceOutput(seq_id, token_id,
                                       {token_id: Logprob(logprob=0.0)}))
            outputs.append(CompletionSequenceGroupOutput(samples, None))
        return [SamplerOutput(outputs=outputs)]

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

    def remove_prompt_adapter(self, prompt_adapter_id: int) -> bool:
        raise NotImplementedError(
            "Prompt adapters are not supported by the simulator.")

    def pin_prompt_adapter(self, prompt_adapter_id: int) -> bool:
        raise NotImplementedError(
            "Prompt adapters are not supported by the simulator.")

    def list_prompt_adapters(self) -> Set[int]:
        return set()

    def check_health(self) -> None:
        # The simulator has no remote workers that can fail.
        return
