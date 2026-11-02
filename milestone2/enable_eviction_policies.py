"""Install FIFO and LFU support into the pinned vLLM v0 cache allocator.

This is a guarded, minimal source transformation: it checks exact source
anchors, preserves unrelated code, writes backups, and is safe to rerun.

From repository root:

    python milestone2/enable_eviction_policies.py --check
    python milestone2/enable_eviction_policies.py --apply

It modifies only:
    vllm/core/evictor.py
    vllm/core/block/cpu_gpu_block_allocator.py
    vllm/core/block/prefix_caching_block.py

Environment selection after installation:
    VLLM_M2_EVICTION_POLICY=lru|fifo|lfu

Semantics:
  - LRU: vLLM's original least-recently-used eviction.
  - FIFO: oldest admitted cached block among evictable blocks; cache hits do
    not change admission order.
  - LFU: lowest count of accesses to that cached content since admission;
    break ties by least-recently-accessed timestamp.
Only blocks with zero active references can be evicted, for all policies.
"""

import argparse
import os
import runpy
import secrets
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
FILES = (
    Path("vllm/core/evictor.py"),
    Path("vllm/core/block/cpu_gpu_block_allocator.py"),
    Path("vllm/core/block/prefix_caching_block.py"),
)
MARKER = "M2_EVICTION_POLICIES"


def replace_one(text: str, old: str, new: str, filename: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(
            f"{filename}: expected exactly one matching code anchor; "
            f"found {count}. Nothing has been modified. "
            "Please send me this file for a branch-specific patch."
        )
    return text.replace(old, new, 1)


def patch_evictor(text: str, filename: str) -> str:
    text = replace_one(
        text,
        "    LRU = enum.auto()\n",
        "    LRU = enum.auto()\n"
        "    FIFO = enum.auto()  # M2_EVICTION_POLICIES\n"
        "    LFU = enum.auto()\n",
        filename,
    )
    text = replace_one(
        text,
        "    @property\n    @abstractmethod\n    def num_blocks(self) -> int:\n"
        "        pass\n",
        "    # Optional instrumentation hooks for alternative policies.\n"
        "    # LRU intentionally ignores both and retains original behavior.\n"
        "    def record_admission(self, content_hash: int) -> None:\n"
        "        pass\n\n"
        "    def record_hit(self, content_hash: int) -> None:\n"
        "        pass\n\n"
        "    @property\n    @abstractmethod\n    def num_blocks(self) -> int:\n"
        "        pass\n",
        filename,
    )
    classes = '''
class FIFOEvictor(Evictor):
    """Evict oldest admitted cached content among currently free blocks.

    Admission is when the cached content is first produced, not when its last
    request releases it; a cache hit never refreshes admission order.
    """

    def __init__(self):
        self.free_table: Dict[int, BlockMetaData] = {}
        self._admission_order: Dict[int, int] = {}
        self._next_order = 0

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.free_table

    def record_admission(self, content_hash: int) -> None:
        if content_hash not in self._admission_order:
            self._admission_order[content_hash] = self._next_order
            self._next_order += 1

    def evict(self) -> Tuple[int, int]:
        if not self.free_table:
            raise ValueError("No usable cache memory left")
        block_id, meta = min(
            self.free_table.items(),
            key=lambda item: (
                self._admission_order[item[1].content_hash],
                -item[1].num_hashed_tokens,
                item[0],
            ),
        )
        self.free_table.pop(block_id)
        self._admission_order.pop(meta.content_hash, None)
        return block_id, meta.content_hash

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float):
        self.record_admission(content_hash)
        self.free_table[block_id] = BlockMetaData(
            content_hash, num_hashed_tokens, last_accessed)

    def update(self, block_id: int, last_accessed: float):
        self.free_table[block_id].last_accessed = last_accessed

    def remove(self, block_id: int):
        if block_id not in self.free_table:
            raise ValueError("Attempting to remove block that's not in the evictor")
        self.free_table.pop(block_id)

    @property
    def num_blocks(self) -> int:
        return len(self.free_table)


class LFUEvictor(Evictor):
    """Evict the least frequently accessed cached content since admission.

    Counts track actual prefix-cache block references, including when a block
    is already active in another sequence. Frequency resets on eviction.
    """

    def __init__(self):
        self.free_table: Dict[int, BlockMetaData] = {}
        self._frequency: Dict[int, int] = {}

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.free_table

    def record_admission(self, content_hash: int) -> None:
        self._frequency.setdefault(content_hash, 0)

    def record_hit(self, content_hash: int) -> None:
        self._frequency[content_hash] = self._frequency.get(content_hash, 0) + 1

    def evict(self) -> Tuple[int, int]:
        if not self.free_table:
            raise ValueError("No usable cache memory left")
        block_id, meta = min(
            self.free_table.items(),
            key=lambda item: (
                self._frequency.get(item[1].content_hash, 0),
                item[1].last_accessed,
                -item[1].num_hashed_tokens,
                item[0],
            ),
        )
        self.free_table.pop(block_id)
        self._frequency.pop(meta.content_hash, None)
        return block_id, meta.content_hash

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float):
        self.record_admission(content_hash)
        self.free_table[block_id] = BlockMetaData(
            content_hash, num_hashed_tokens, last_accessed)

    def update(self, block_id: int, last_accessed: float):
        self.free_table[block_id].last_accessed = last_accessed

    def remove(self, block_id: int):
        if block_id not in self.free_table:
            raise ValueError("Attempting to remove block that's not in the evictor")
        self.free_table.pop(block_id)

    @property
    def num_blocks(self) -> int:
        return len(self.free_table)


'''
    text = replace_one(
        text,
        "def make_evictor(eviction_policy: EvictionPolicy) -> Evictor:\n"
        "    if eviction_policy == EvictionPolicy.LRU:\n"
        "        return LRUEvictor()\n"
        "    else:\n"
        "        raise ValueError(f\"Unknown cache eviction policy: {eviction_policy}\")\n",
        classes +
        "def make_evictor(eviction_policy: EvictionPolicy) -> Evictor:\n"
        "    if eviction_policy == EvictionPolicy.LRU:\n"
        "        return LRUEvictor()\n"
        "    if eviction_policy == EvictionPolicy.FIFO:\n"
        "        return FIFOEvictor()\n"
        "    if eviction_policy == EvictionPolicy.LFU:\n"
        "        return LFUEvictor()\n"
        "    raise ValueError(f\"Unknown cache eviction policy: {eviction_policy}\")\n",
        filename,
    )
    return text


def patch_allocator(text: str, filename: str) -> str:
    text = replace_one(
        text,
        "from typing import Dict, FrozenSet, List, Optional, Tuple\n",
        "import os\n"
        "from typing import Dict, FrozenSet, List, Optional, Tuple\n",
        filename,
    )
    text = replace_one(
        text,
        "from vllm.core.block.prefix_caching_block import PrefixCachingBlockAllocator\n",
        "from vllm.core.block.prefix_caching_block import PrefixCachingBlockAllocator\n"
        "from vllm.core.evictor import EvictionPolicy\n",
        filename,
    )
    text = replace_one(
        text,
        '        elif allocator_type == "prefix_caching":\n'
        "            gpu_allocator = PrefixCachingBlockAllocator(\n",
        '        elif allocator_type == "prefix_caching":\n'
        '            policy_name = os.environ.get("VLLM_M2_EVICTION_POLICY", "lru")\n'
        '            # M2_EVICTION_POLICIES: select only explicitly supported policies.\n'
        '            try:\n'
        '                eviction_policy = EvictionPolicy[policy_name.upper()]\n'
        '            except KeyError as error:\n'
        '                raise ValueError(\n'
        '                    f"Unknown eviction policy {policy_name!r}; use lru, fifo, or lfu"\n'
        '                ) from error\n'
        "            gpu_allocator = PrefixCachingBlockAllocator(\n",
        filename,
    )
    text = replace_one(
        text,
        "            gpu_allocator = PrefixCachingBlockAllocator(\n"
        "                num_blocks=num_gpu_blocks,\n"
        "                block_size=block_size,\n"
        "                block_ids=gpu_block_ids,\n"
        "            )\n",
        "            gpu_allocator = PrefixCachingBlockAllocator(\n"
        "                num_blocks=num_gpu_blocks,\n"
        "                block_size=block_size,\n"
        "                block_ids=gpu_block_ids,\n"
        "                eviction_policy=eviction_policy,\n"
        "            )\n",
        filename,
    )
    text = replace_one(
        text,
        "            cpu_allocator = PrefixCachingBlockAllocator(\n"
        "                num_blocks=num_cpu_blocks,\n"
        "                block_size=block_size,\n"
        "                block_ids=cpu_block_ids,\n"
        "            )\n",
        "            cpu_allocator = PrefixCachingBlockAllocator(\n"
        "                num_blocks=num_cpu_blocks,\n"
        "                block_size=block_size,\n"
        "                block_ids=cpu_block_ids,\n"
        "                eviction_policy=eviction_policy,\n"
        "            )\n",
        filename,
    )
    return text


def patch_prefix_cache(text: str, filename: str) -> str:
    text = replace_one(
        text,
        "        refcount = self._refcounter.incr(block_id)\n"
        "        if refcount == 1:\n",
        "        refcount = self._refcounter.incr(block_id)\n"
        "        # M2_EVICTION_POLICIES: track every cached-content reuse.\n"
        "        self.evictor.record_hit(block.content_hash)\n"
        "        if refcount == 1:\n",
        filename,
    )
    text = replace_one(
        text,
        "            self._cached_blocks[block.content_hash] = block.block_id\n"
        "            # Mark this block as touched so that it can be marked as\n",
        "            self._cached_blocks[block.content_hash] = block.block_id\n"
        "            # M2_EVICTION_POLICIES: FIFO tracks original admission order.\n"
        "            self.evictor.record_admission(block.content_hash)\n"
        "            # Mark this block as touched so that it can be marked as\n",
        filename,
    )
    return text


def self_test_evictors() -> None:
    namespace = runpy.run_path(str(ROOT / "vllm" / "core" / "evictor.py"))
    policy = namespace["EvictionPolicy"]
    factory = namespace["make_evictor"]
    assert isinstance(factory(policy.LRU), namespace["LRUEvictor"])

    fifo = factory(policy.FIFO)
    fifo.record_admission(101)
    fifo.record_admission(202)
    fifo.add(2, 202, 16, 1.0)
    fifo.add(1, 101, 16, 2.0)
    assert fifo.evict() == (1, 101), "FIFO must evict oldest admission"

    lfu = factory(policy.LFU)
    lfu.record_admission(101)
    lfu.record_admission(202)
    lfu.record_hit(101)
    lfu.record_hit(101)
    lfu.record_hit(202)
    lfu.add(1, 101, 16, 1.0)
    lfu.add(2, 202, 16, 2.0)
    assert lfu.evict() == (2, 202), "LFU must evict fewer hits"
    print("LRU/FIFO/LFU policy checks passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true",
                       help="Check source compatibility without modifying files")
    group.add_argument("--apply", action="store_true",
                       help="Back up and install the code changes")
    group.add_argument("--self-test", action="store_true",
                       help="Verify eviction policy behavior after installation")
    args = parser.parse_args()

    inputs = {}
    for relative in FILES:
        path = ROOT / relative
        if not path.is_file():
            parser.error(f"Required vLLM source file missing: {path}")
        inputs[relative] = path.read_text(encoding="utf-8")

    installed = [MARKER in text for text in inputs.values()]
    if all(installed):
        if args.self_test:
            self_test_evictors()
        else:
            print("FIFO and LFU support is already installed in all three files.")
        return
    if args.self_test:
        parser.error(
            "Eviction policies are not installed. Run --check, then --apply first."
        )
    if any(installed):
        parser.error(
            "Only some files contain the eviction-policy patch. "
            "No files changed; inspect your current git diff before continuing."
        )

    transforms = (patch_evictor, patch_allocator, patch_prefix_cache)
    transformed = {}
    for relative, transform in zip(FILES, transforms):
        updated = transform(inputs[relative], str(relative))
        compile(updated, str(relative), "exec")
        transformed[relative] = updated

    if args.check:
        print("Compatible source code detected. All three patches validate.")
        print("Run: python milestone2/enable_eviction_policies.py --apply")
        return

    backup_root = ROOT / "milestone2" / "backups"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_dir = backup_root / f"eviction_{stamp}_{secrets.token_hex(3)}"
    backup_dir.mkdir(parents=True, exist_ok=False)
    for relative in FILES:
        backup_file = backup_dir / relative
        backup_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, backup_file)

    changed = []
    try:
        for relative in FILES:
            target = ROOT / relative
            temp_name = None
            try:
                with tempfile.NamedTemporaryFile(
                    "w", encoding="utf-8", dir=target.parent,
                    prefix=".m2-eviction-", delete=False
                ) as temp:
                    temp_name = temp.name
                    temp.write(transformed[relative])
                    temp.flush()
                    os.fsync(temp.fileno())
                os.chmod(temp_name, target.stat().st_mode)
                os.replace(temp_name, target)
                changed.append(relative)
            finally:
                if temp_name and os.path.exists(temp_name):
                    os.unlink(temp_name)
    except Exception:
        # Recover from any partial write before reporting failure.
        for relative in changed:
            shutil.copy2(backup_dir / relative, ROOT / relative)
        raise

    print("Installed FIFO and LFU eviction-policy support.")
    print("Original files backed up to:", backup_dir)
    print("Select a policy using VLLM_M2_EVICTION_POLICY=lru|fifo|lfu")
    print("Validate policies: python milestone2/enable_eviction_policies.py --self-test")
    print("Next: python -m pytest tests/simulator -q")


if __name__ == "__main__":
    main()
