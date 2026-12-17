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

    def test_subtree_evicts_leaf_before_root(self) -> None:
        lib_path = ROOT / "target" / "finalist_kv.dll"
        if not lib_path.exists():
            lib_path = ROOT / "target" / "finalist_kv.so"
        blocks = [MockKVCacheBlock(block_id=i, block_hash=None) for i in range(32)]
        q = CaughtKVFreeBlockQueue(blocks, lib_path, total_blocks=32, use_pyo3=True)
        used = q.popleft_n(32)
        for blk in used:
            blk.block_hash = 7000 + blk.block_id
        # vLLM frees in reverse order (leaf 31 first, root 0 last)
        rev = list(reversed(used))
        q.append_n(rev)
        # Promote all 32 blocks to Main via 2 hits each
        for _ in range(2):
            for blk in rev:
                q.remove(blk)
            q.append_n(rev)
        # Evict 1 block: leaf (block_id=31) must be evicted before root (block_id=0)
        evicted = q.popleft()
        self.assertEqual(evicted.block_id, 31)

    def test_observe_zero_touch_matches_lru(self) -> None:
        from benchmarks.microbench_queues import StockLRUQueue

        lib_path = ROOT / "target" / "finalist_kv.dll"
        if not lib_path.exists():
            lib_path = ROOT / "target" / "finalist_kv.so"
        lru = StockLRUQueue([MockKVCacheBlock(i) for i in range(10)])
        obs = CaughtKVFreeBlockQueue([MockKVCacheBlock(i) for i in range(10)], lib_path, total_blocks=10, use_pyo3=True, mode="observe")
        self.assertEqual(obs.active_policy_name, "lru")
        b_lru = lru.popleft_n(6)
        b_obs = obs.popleft_n(6)
        self.assertEqual([b.block_id for b in b_lru], [b.block_id for b in b_obs])
        for b in b_lru:
            b.block_hash = 100 + b.block_id
        for b in b_obs:
            b.block_hash = 100 + b.block_id
        lru.append_n(b_lru)
        obs.append_n(b_obs)
        # Next 4 pops must also match Stock LRU identically
        self.assertEqual(
            [b.block_id for b in lru.popleft_n(4)],
            [b.block_id for b in obs.popleft_n(4)],
        )

    def test_fail_closed_invalid_library_falls_back(self) -> None:
        with self.assertRaises(Exception):
            CaughtKVFreeBlockQueue([MockKVCacheBlock(0)], ROOT / "nonexistent_policy.dll", total_blocks=1, use_pyo3=True)

    def test_xray_noisy_neighbor_and_break_block_in_lru_mode(self) -> None:
        lib_path = ROOT / "target" / "finalist_kv.dll"
        if not lib_path.exists():
            lib_path = ROOT / "target" / "finalist_kv.so"
        q = CaughtKVFreeBlockQueue([MockKVCacheBlock(i) for i in range(16)], lib_path, total_blocks=16, use_pyo3=True, mode="auto")
        self.assertEqual(q.active_policy_name, "lru")
        tid_a, tid_b = 0xA11CE, 0xB0B

        # Tenant A allocates 12 blocks
        q.set_tenant(tid_a)
        blks_a = q.popleft_n(12)
        for i, b in enumerate(blks_a):
            b.block_hash = 1000 + i
        q.append_n(list(reversed(blks_a)))

        # Tenant B allocates 12 blocks (evicts Tenant A's blocks while in LRU mode)
        q.set_tenant(tid_b)
        blks_b = q.popleft_n(12)
        for i, b in enumerate(blks_b):
            b.block_hash = 2000 + i
        q.append_n(list(reversed(blks_b)))

        # Tenant A misses on block 11 (evicted by Tenant B -> EVICTED_NOISY_NEIGHBOR)
        q.record_request_attribution(tid_a, [1000 + i for i in range(12)], 1011, 0, 12)
        # Tenant A grows suffix at block 10 (first_miss_idx=10 >= watermark=0 -> NEW_SUFFIX, watermark=10)
        q.record_request_attribution(tid_a, [1000 + i for i in range(10)] + [8010, 8011], 8010, 10, 12)
        # Tenant A diverges at block 6 (< watermark=10 -> PROMPT_DIVERGED at break_block=6)
        q.record_request_attribution(tid_a, [1000 + i for i in range(6)] + [9006 + i for i in range(6)], 9006, 6, 12)

        rep = q.get_xray_report()
        ta = rep["tenants"][tid_a]
        self.assertGreater(ta["evicted_noisy_neighbor"], 0)
        self.assertEqual(ta["top_evictor"][0], tid_b)
        self.assertGreater(ta["new_suffix"], 0)
        self.assertGreater(ta["prompt_diverged"], 0)
        self.assertEqual(ta["top_break_block"][0], 6)

    def test_live_midflight_transitions_preserve_blockpool_invariants(self) -> None:
        lib_path = ROOT / "target" / "finalist_kv.dll"
        if not lib_path.exists():
            lib_path = ROOT / "target" / "finalist_kv.so"
        cap = 32
        q = CaughtKVFreeBlockQueue([MockKVCacheBlock(i) for i in range(cap)], lib_path, total_blocks=cap, use_pyo3=True, mode="auto")
        in_flight: list[MockKVCacheBlock] = []
        for step in range(300):
            if q.num_free_blocks >= 8:
                popped = q.popleft_n(8)
                for b in popped:
                    b.block_hash = 5000 + (step % 20) * 8 + b.block_id
                in_flight.extend(popped)
            if in_flight:
                ret = in_flight[:8]
                in_flight = in_flight[8:]
                q.append_n(list(reversed(ret)))
            # Periodically remove a free block and re-append
            free = q.get_all_free_blocks()
            if free:
                target = free[-1]
                q.remove(target)
                q.append(target)
            # Trigger shadow window evaluations
            q.record_request_attribution(0xA11CE, [100 + i for i in range(12)], 100, 0, 12)
            self.assertEqual(q.num_free_blocks + len(in_flight), cap)
        # Drain all remaining free blocks and verify zero duplicates/leaks
        drained = q.popleft_n(q.num_free_blocks)
        all_ids = {b.block_id for b in drained} | {b.block_id for b in in_flight}
        self.assertEqual(len(all_ids), cap)

    def test_simulated_prime_probe_isolation(self) -> None:
        import random

        lib_path = ROOT / "target" / "finalist_kv.dll"
        if not lib_path.exists():
            lib_path = ROOT / "target" / "finalist_kv.so"
        cap = 192
        tid_att, tid_vic = 0xA77, 0xF1C
        rng = random.Random(7)
        probes = [[10000 + m * 20 + k for k in range(8)] for m in range(11)]  # 11*8 = 88 <= 96 lease

        for mode in ("observe", "strict_lease"):
            p_len = 10 if mode == "observe" else 8
            probes = [[10000 + m * 20 + k for k in range(p_len)] for m in range(11)]
            q = CaughtKVFreeBlockQueue([MockKVCacheBlock(i) for i in range(cap)], lib_path, total_blocks=cap, use_pyo3=True, mode=mode)
            if mode == "strict_lease":
                q.set_tenant_policy(tid_att, 64, 128, 0, 96)
                q.set_tenant_policy(tid_vic, 64, 128, 0, 96)
            res: dict[int, MockKVCacheBlock] = {}
            att_misses_per_round = []
            secrets = [rng.choice([0, 32, 64, 96]) for _ in range(40)]
            cold = 50000
            for l_sec in secrets:
                # Prime attacker
                q.set_tenant(tid_att)
                for p in probes:
                    miss = [h for h in p if h not in res]
                    hits = [res[h] for h in p if h in res]
                    for b in hits:
                        q.remove(b)
                    if miss:
                        ev = q.popleft_n(len(miss))
                        for b, h in zip(ev, miss):
                            if b.block_hash is not None and res.get(b.block_hash) is b:
                                del res[b.block_hash]
                            b.block_hash = h
                            res[h] = b
                        q.append_n(list(reversed(ev)))
                    if hits:
                        q.append_n(list(reversed(hits)))
                # Victim secret
                if l_sec > 0:
                    q.set_tenant(tid_vic)
                    ev = q.popleft_n(l_sec)
                    for b in ev:
                        if b.block_hash is not None and res.get(b.block_hash) is b:
                            del res[b.block_hash]
                        b.block_hash = cold
                        res[cold] = b
                        cold += 1
                    q.append_n(list(reversed(ev)))
                # Probe attacker
                q.set_tenant(tid_att)
                misses = sum(1 for p in reversed(probes) if any(h not in res for h in p))
                att_misses_per_round.append(misses)

            if mode == "strict_lease":
                lt = q.get_lease_telemetry()
                self.assertEqual(lt["sync_cross_tenant_evictions"], 0)
                self.assertEqual(lt["emergency_cross_evictions"], 0)
                self.assertEqual(sum(att_misses_per_round), 0)
            else:
                self.assertGreater(sum(att_misses_per_round), 0)

    def test_pin_prefix_protection(self) -> None:
        lib_path = ROOT / "target" / "finalist_kv.dll"
        if not lib_path.exists():
            lib_path = ROOT / "target" / "finalist_kv.so"
        cap = 32
        tid_v = 0xE17E
        q = CaughtKVFreeBlockQueue([MockKVCacheBlock(i) for i in range(cap)], lib_path, total_blocks=cap, use_pyo3=True, mode="strict_lease")
        q.set_tenant_policy(tid_v, 16, 32, 16, 32)
        q.set_tenant(tid_v)
        blks = q.popleft_n(32)
        for i, b in enumerate(blks):
            b.block_hash = 3000 + i
        # Append in forward order with explicit depth 0..31 so depth 0..15 (pinned) are at the front
        for i, b in enumerate(blks):
            q.append(b, prefix_depth=i, prompt_blocks=32)
        # Evict 8 blocks: pinned blocks (depth < 16) must be skipped
        ev = q.popleft_n(8)
        lt = q.get_lease_telemetry()
        self.assertGreater(lt["pin_protected_skips"], 0)
        self.assertTrue(all(b.block_id >= 16 for b in ev))


if __name__ == "__main__":
    unittest.main()
