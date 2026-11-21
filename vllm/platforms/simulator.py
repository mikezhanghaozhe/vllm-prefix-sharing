from typing import TYPE_CHECKING, Optional

from .interface import Platform, PlatformEnum

if TYPE_CHECKING:
    from vllm.config import VllmConfig
else:
    VllmConfig = None


class SimulatorPlatform(Platform):
    """Platform used when no accelerator is found. Model execution is
    replaced by the trace-driven SimulatorExecutor; engine-level behaviour
    (async output processing, block size) follows the CUDA platform so the
    scheduler runs as it would on a GPU."""
    _enum = PlatformEnum.UNSPECIFIED
    device_name: str = "simulator"
    device_type: str = "cpu"
    dispatch_key: str = "CPU"

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return "simulator"

    @classmethod
    def is_async_output_supported(cls, enforce_eager: Optional[bool]) -> bool:
        # Same rule as CUDA.
        return not enforce_eager

    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        from vllm.executor.simulator_executor import SimulatorExecutor

        # Both v0 engines (LLMEngine and AsyncLLMEngine) use an executor
        # class given as the backend.
        vllm_config.parallel_config.distributed_executor_backend = (
            SimulatorExecutor)

        cache_config = vllm_config.cache_config
        if cache_config and cache_config.block_size is None:
            cache_config.block_size = 16
