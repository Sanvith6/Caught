"""Unit tests for CaughtKVFreeBlockQueue vLLM V1 drop-in adapter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integrations.vllm_v1_caught_queue import CaughtKVFreeBlockQueue  # noqa: E402


@dataclass
class MockKVCacheBlock:
    block_id: int
    block_hash: int | None = None


class TestCaughtKVFreeBlockQueue(unittest.TestCase):
    def test_invariants_and_no_leaks(self) -> None:
        lib_path = ROOT / "target" / "finalist_kv.dll"
        if not lib_path.exists():
            lib_path = ROOT / "target" / "finalist_kv.so"
        blocks = [MockKVCacheBlock(block_id=i, block_hash=None) for i in range(20)]
        q = CaughtKVFreeBlockQueue(blocks, lib_path, total_blocks=20)
        self.assertEqual(q.num_free_blocks, 20)

        # Pop 10 blocks, assign hashes, append back
        popped = q.popleft_n(10)
        self.assertEqual(len(popped), 10)
        self.assertEqual(q.num_free_blocks, 10)
        for blk in popped:
            blk.block_hash = 1000 + blk.block_id
        q.append_n(popped)
        self.assertEqual(q.num_free_blocks, 20)

        # Hit (remove) a cached block, then append again
        target = popped[0]
        q.remove(target)
        self.assertEqual(q.num_free_blocks, 19)
        q.append(target)
        self.assertEqual(q.num_free_blocks, 20)

        # Drain all 20 blocks and verify zero leaks
        all_free = q.get_all_free_blocks()
        self.assertEqual(len(all_free), 20)
        drained = q.popleft_n(20)
        self.assertEqual(len({b.block_id for b in drained}), 20)
        self.assertEqual(q.num_free_blocks, 0)

    def test_promotions_and_bypass(self) -> None:
        lib_path = ROOT / "target" / "finalist_kv.dll"
        if not lib_path.exists():
            lib_path = ROOT / "target" / "finalist_kv.so"
        blocks = [MockKVCacheBlock(block_id=i, block_hash=None) for i in range(10)]
        q = CaughtKVFreeBlockQueue(blocks, lib_path, total_blocks=10)
        # Fill cache with 10 blocks, hit block 0 twice, then evict to trigger small_promotions > 0
        used = q.popleft_n(10)
        for blk in used:
            blk.block_hash = 500 + blk.block_id
        q.append_n(used)
        for _ in range(2):
            q.remove(used[0])
            q.append(used[0])
        _ = q.popleft_n(10)
        self.assertGreater(q.small_promotions, 0)
        # Append a 10-block prompt at 100% fill (has_evicted=True) to trigger tail bypass
        tail_blocks = [MockKVCacheBlock(block_id=100 + i, block_hash=9000 + i) for i in range(10)]
        q.append_n(tail_blocks)
        self.assertGreater(q.bypass_count, 0)

    def test_pyo3_active_and_ctypes_fallback(self) -> None:
        lib_path = ROOT / "target" / "finalist_kv.dll"
        if not lib_path.exists():
            lib_path = ROOT / "target" / "finalist_kv.so"
        for use_pyo3 in (True, False):
            blocks = [MockKVCacheBlock(block_id=i, block_hash=None) for i in range(10)]
            q = CaughtKVFreeBlockQueue(blocks, lib_path, total_blocks=10, use_pyo3=use_pyo3)
            self.assertEqual(q._native is not None, use_pyo3)
            used = q.popleft_n(10)
            for blk in used:
                blk.block_hash = 500 + blk.block_id
            q.append_n(used)
            for _ in range(2):
                q.remove(used[0])
                q.append(used[0])
            _ = q.popleft_n(10)
            self.assertGreater(q.small_promotions, 0)

    def test_arc_baseline_queue(self) -> None:
        from benchmarks.arc_baseline_queue import PurePythonARCFreeBlockQueue

        blocks = [MockKVCacheBlock(block_id=i, block_hash=None) for i in range(10)]
        q = PurePythonARCFreeBlockQueue(blocks, total_blocks=10)
        self.assertEqual(q.num_free_blocks, 10)
        used = q.popleft_n(5)
        for blk in used:
            blk.block_hash = 200 + blk.block_id
        q.append_n(used)
        self.assertEqual(q.num_free_blocks, 10)
        q.remove(used[0])
        self.assertEqual(q.num_free_blocks, 9)
        q.append(used[0])
        self.assertEqual(q.num_free_blocks, 10)


if __name__ == "__main__":
    unittest.main()
