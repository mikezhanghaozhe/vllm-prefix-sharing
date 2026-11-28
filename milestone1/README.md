# Milestone 1: a trace-driven simulator inside vLLM

Our experiment does not need expensive GPU. Instead, we replace GPU with a simulator inside vLLM. The prompt and **response** are loaded in a trace file once at start. Then when client sends request to vLLM server, simulator "generate" response from the trace file and pass back to client.

Note that everything on top of the executor stays the same; we only replace the executor with a simulator.

How to test it: see the [root README](../README.md).

## Where the change sits

vLLM's [architecture overview](../docs/source/design/arch_overview.rst):
the `LLMEngine` handles input processing, scheduling and output processing, and
hands each step to an **executor**, whose workers run the model. The online API
server drives an `LLMEngine` running in its own engine process. We replace only
the executor:

```mermaid
flowchart TD
    client["Client (curl, run.py)"] --> api["OpenAI API server"]
    api --> engine["LLMEngine (engine process)<br/>tokenize · schedule · process outputs"]
    engine --> sched["Scheduler, block manager, prefix cache<br/>(unchanged)"]
    engine --> exec{"Executor"}
    exec -. "on a GPU" .-> gpu["Worker → model runner → model"]
    exec == "Milestone 1" ==> sim["SimulatorExecutor → Simulator<br/>next token from the trace"]
```

The executor is the one place where the model runs, so replacing it keeps
everything else vLLM does unchanged. That's why `scheduler.py` and
`llm_engine.py` needed no changes.

| File | Change |
| --- | --- |
| `vllm/simulator.py` | `Simulator`: loads the trace and returns each request's next token, then EOS |
| `vllm/executor/simulator_executor.py` | `SimulatorExecutor`: no forward pass; sizes the KV cache from simulated memory; records cached tokens as the model runner would |
| `vllm/platforms/simulator.py`, `vllm/platforms/__init__.py` | With no GPU found, vLLM picks the simulator platform, which selects `SimulatorExecutor` |
| `vllm/config.py`, `vllm/engine/arg_utils.py` | Flags `--simulator-trace` and `--simulator-kv-cache-memory-gb` (default 8) |
| `vllm/entrypoints/launcher.py`, `vllm/entrypoints/openai/api_server.py` | This is a bug related to MacOS on vLLM side (upstream fixed this the same way in v0.7.3, PR #13113) |
| `tests/simulator/` | Tests for trace replay, continuous batching, prefix caching, preemption, online endpoints |

## Trace format and matching

One JSON object per line:

```json
{"prompt": "The quick brown fox", "response": " jumps over the lazy dog."}
{"messages": [{"role": "user", "content": "Hi"}], "response": "Hello!"}
{"request_id": "cmpl-m2-394-0-0", "prompt_token_ids": [...], "response_token_ids": [...]}
```

## Notes

- **KV cache size:** blocks = simulated memory ÷ the model's KV bytes per
  block. `--num-gpu-blocks-override` takes precedence.
- **Latency** We did not add latency to the simulator
- **On a machine with a GPU,** set `VLLM_FORCE_SIMULATOR=1` (added in
  Milestone 2) to use the simulator anyway.
- **Simulator tight couping:** The following issue does not affect the correctness and is self-contained. The initial implementation of the simulator assumes that trace does not have a pre-assigned ID. However, in Milestone 2/3, we do have a trace ID and it prevents two requests with the same prompt mixing up the response. We then decided to prioritize on the trace ID, while leaving the old approach as a fallback (making the logics a bit complicated). Additionally, this approach relies on trace ID (produced by milestone2/run.py) having the same format as vLLM produced ID. 