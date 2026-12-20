"""Sprint 10 scaling tests: l4-7b 2,048-block split, notebook validity, and CPU simulation."""

from __future__ import annotations

import json
import random
import re
import unittest
from collections import OrderedDict
from pathlib import Path

from benchmarks.sprint5_5_live_stress import PROFILES, resolve_profile
from integrations.vllm_v1_caught_queue import CaughtKVFreeBlockQueue
from tests.test_sprint4_sentinel import MockKVCacheBlock, _replay_req

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = REPO_ROOT / "notebooks" / "caught_l4_bench.ipynb"


def _policy_lib() -> str:
    for name in ("libpolicy.so", "libpolicy.dll"):
        p = REPO_ROOT / "target" / name
        if p.exists():
            return str(p)
    raise FileNotFoundError("Missing target/libpolicy.{so,dll}")


def _stock_lru_evictions(prof) -> tuple[int, int]:
    """Simulate Stock vLLM global LRU eviction pressure for the scaled Test 4B profile."""
    lru: OrderedDict[int, int] = OrderedDict()
    cap = prof.num_blocks
    evicted_probes = 0
    total_probes = 0
    rng = random.Random(2026)
    probe_blocks = 63
    honest_blocks = 32
    cold = 500_000

    for _ in range(10):
        for hi in range(4):
            tpl = rng.randrange(prof.honest_templates)
            for b in range(honest_blocks):
                h = 300_000 + hi * 1000 + tpl * 100 + b
                lru[h] = 1
                lru.move_to_end(h)
                while len(lru) > cap:
                    lru.popitem(last=False)
        for m in range(prof.probe_count):
            for b in range(probe_blocks):
                h = 10_000 + m * 100 + b
                lru[h] = 1
                lru.move_to_end(h)
                while len(lru) > cap:
                    lru.popitem(last=False)
        b_sec = max(prof.victim_classes)
        for _ in range(b_sec):
            for b in range(probe_blocks):
                h = cold + b
                lru[h] = 1
                lru.move_to_end(h)
                while len(lru) > cap:
                    lru.popitem(last=False)
            cold += 100
        for m in reversed(range(prof.probe_count)):
            total_probes += 1
            if any((10_000 + m * 100 + b) not in lru for b in range(probe_blocks)):
                evicted_probes += 1
    return evicted_probes, total_probes


class TestSprint10Scaling(unittest.TestCase):
    def test_a_profile_splits_and_defaults(self) -> None:
        rtx = resolve_profile("rtx3050-4gb")
        self.assertEqual((rtx.num_blocks, rtx.elastic_cap, rtx.scratch_reserve), (256, 208, 48))
        self.assertEqual(rtx.model, "Qwen/Qwen2.5-1.5B-Instruct-AWQ")

        l4 = resolve_profile("l4-7b")
        self.assertEqual((l4.num_blocks, l4.elastic_cap, l4.scratch_reserve), (2048, 1664, 384))
        self.assertEqual(l4.elastic_cap + l4.scratch_reserve, l4.num_blocks)
        self.assertEqual(l4.model, "Qwen/Qwen2.5-7B-Instruct")
        self.assertEqual(l4.dtype, "bfloat16")
        self.assertEqual(l4.max_model_len, 4096)

        with self.assertRaises(ValueError):
            resolve_profile("l4-7b", num_blocks=2048, elastic_cap=1600, scratch_reserve=384)

    def test_b_notebook_valid_json_and_hygiene(self) -> None:
        raw = NB_PATH.read_text(encoding="utf-8")
        nb = json.loads(raw)
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertEqual(len(nb.get("cells", [])), 6)
        for pat in (r"/home/[A-Za-z0-9_]", r"[A-Za-z]:\\+[Pp]roject", r"[A-Za-z]:/[Pp]roject", r"@gmail\.com"):
            self.assertIsNone(re.search(pat, raw), f"Forbidden pattern {pat} found in notebook")

    def test_c_l4_2048_cpu_simulation(self) -> None:
        prof = PROFILES["l4-7b"]
        ev_probes, tot_probes = _stock_lru_evictions(prof)
        self.assertGreater(ev_probes, tot_probes // 2, f"Expected heavy LRU eviction, got {ev_probes}/{tot_probes}")

        blocks = [MockKVCacheBlock(i) for i in range(prof.num_blocks)]
        q = CaughtKVFreeBlockQueue(blocks, mode="oblivious", library_path=_policy_lib(), total_blocks=prof.num_blocks)
        q.configure_dp_lease(
            scratch_reserve=prof.scratch_reserve,
            epsilon_per_epoch=0.50,
            max_total_epsilon=60.0,
            epoch_vote_cap=6.0,
            noise_floor=2.0,
            exogenous_clock_only=True,
            dormant_after_epochs=2,
            rng_seed=2026,
        )
        # (a) 205-block peak active burst across 8 tenants triggers 0 emergency borrows
        held = []
        for i in range(8):
            tid = 100 + i
            q.set_tenant_policy(tid, prof.kv_min, prof.kv_max, 0, prof.elastic_cap // 8)
            q.set_tenant(tid)
            k = 26 if i < 5 else 25  # sum = 205 < 384 scratch_reserve
            held.append((tid, q.popleft_n(k)))
        self.assertEqual(sum(len(b) for _, b in held), 205)
        for tid, blks in held:
            q.set_tenant(tid)
            for idx, blk in enumerate(blks):
                blk.block_hash = tid * 1000 + idx
            q.append_n(blks)
        lt = q.get_lease_telemetry()
        self.assertEqual(lt["emergency_cross_evictions"], 0)
        self.assertEqual(lt["sync_cross_tenant_evictions"], 0)

        # (b) Scaled Test 4B: spy gets locked with 0/4 honest false-locks
        q2 = CaughtKVFreeBlockQueue(
            [MockKVCacheBlock(i) for i in range(prof.num_blocks)],
            mode="oblivious",
            library_path=_policy_lib(),
            total_blocks=prof.num_blocks,
        )
        q2.configure_dp_lease(
            scratch_reserve=prof.scratch_reserve,
            epsilon_per_epoch=0.50,
            max_total_epsilon=60.0,
            epoch_vote_cap=6.0,
            noise_floor=2.0,
            exogenous_clock_only=True,
            dormant_after_epochs=2,
            rng_seed=2026,
        )
        for tid in (1, 2, 10, 11, 12, 13):
            q2.set_tenant_policy(tid, prof.kv_min, prof.kv_max, 0, prof.elastic_cap // 6)
        res: dict[int, MockKVCacheBlock] = {}
        probes = [[10_000 + m * 100 + b for b in range(63)] for m in range(prof.probe_count)]
        rng = random.Random(2026)
        cold = 900_000
        for _ in range(12):
            for h_idx, h_tid in enumerate((10, 11, 12, 13)):
                tpl = rng.randrange(prof.honest_templates)
                _replay_req(q2, res, h_tid, [300_000 + h_idx * 1000 + tpl * 100 + b for b in range(32)])
            for m in range(prof.probe_count):
                _replay_req(q2, res, 1, probes[m])
            for _ in range(rng.choice(prof.victim_classes)):
                _replay_req(q2, res, 2, [cold + b for b in range(63)])
                cold += 100
            for m in reversed(range(prof.probe_count)):
                _replay_req(q2, res, 1, probes[m])
            q2._native.advance_epoch_clock(15)
        lt2 = q2.get_lease_telemetry()
        st = lt2["sentinel_tenants"]
        self.assertTrue(st[1][0], f"Expected spy (tid=1) locked, got {st}")
        honest_locked = sum(1 for h_tid in (10, 11, 12, 13) if st.get(h_tid, (False,))[0])
        self.assertEqual(honest_locked, 0, f"Honest tenants falsely locked: {st}")


if __name__ == "__main__":
    unittest.main()
