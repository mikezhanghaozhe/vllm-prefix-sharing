import asyncio
import time
from typing import List, Set, Tuple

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
    """Executor that skips model execution and returns tokens from the
    Simulator. Everything above the executor (scheduler, block manager,
    prefix caching, output processing) runs as it would on a GPU."""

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
        sim_config = self.vllm_config.simulator_config
        self.simulator = Simulator(sim_config, tokenizer,
                                   self.cache_config.block_size)

        # --- M2: prefix sharing measurement and eviction policy -----------
        # LLMEngine builds the executor before the schedulers (and so before
        # the block allocators), which is what makes installing the evictors
        # here work.
        self.tracker = None
        stats_path = getattr(sim_config, "stats_path", None)
        policy = getattr(sim_config, "eviction_policy", "lru")
        caching = bool(self.cache_config.enable_prefix_caching)
        if stats_path:
            from vllm.prefix_tracker import PrefixCacheTracker
            self.tracker = PrefixCacheTracker(
                block_size=self.cache_config.block_size,
                path=stats_path,
                track_blocks=caching)
        if caching and (self.tracker is not None or policy != "lru"):
            from vllm.core import sim_evictors
            sim_evictors.install(policy, self.tracker)
        elif policy != "lru":
            logger.warning("--simulator-eviction-policy=%s has no effect "
                           "without --enable-prefix-caching.", policy)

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
        logger.info("Simulated KV cache: # GPU blocks: %d, # CPU blocks: %d",
                    num_gpu_blocks, num_cpu_blocks)

    def _track_prompt(self, metadata, num_hit_blocks: int,
                      now: float) -> None:
        # Match the trace entry now (idempotent) so that the request can be
        # attributed to its conversation / turn.
        first = next(iter(metadata.seq_data.values()))
        self.simulator.get_response(metadata.request_id,
                                    first.get_prompt_token_ids())
        self.tracker.on_prompt_step(metadata.request_id,
                                    self.simulator.get_meta(
                                        metadata.request_id),
                                    metadata.seq_data, num_hit_blocks, now)

    def _simulate_step(
            self, execute_model_req: ExecuteModelRequest) -> SamplerOutput:
        # A real model runner processes the previous step's outputs while
        # the GPU is busy; do it at the same point in the step.
        if execute_model_req.async_callback is not None:
            execute_model_req.async_callback()

        self.simulator.free_requests(execute_model_req.finished_requests_ids)
        tracker = self.tracker
        if tracker is not None:
            tracker.free_requests(execute_model_req.finished_requests_ids)
        now = time.time()

        outputs: List[CompletionSequenceGroupOutput] = []
        for metadata in execute_model_req.seq_group_metadata_list:
            # Record prefix cache hits the way ModelRunner does
            # (_compute_for_prefix_cache_hit), so RequestOutput reports them.
            num_hit_blocks = 0
            if (metadata.is_prompt and metadata.computed_block_nums
                    and self.model_config.get_sliding_window() is None):
                num_hit_blocks = len(metadata.computed_block_nums)
                num_cached_tokens = (num_hit_blocks *
                                     self.cache_config.block_size)
                for seq_data in metadata.seq_data.values():
                    seq_data.update_num_cached_tokens(num_cached_tokens)
            if tracker is not None:
                if metadata.is_prompt:
                    self._track_prompt(metadata, num_hit_blocks, now)
                else:
                    for seq_id, seq_data in metadata.seq_data.items():
                        tracker.on_decode_step(metadata.request_id, seq_id,
                                               seq_data, now)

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
