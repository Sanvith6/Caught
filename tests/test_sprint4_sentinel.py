"""Sprint 4 exit-gate tests: Sentinel zero-false-positive, multi-turn attack, single-prompt, and utility."""

from __future__ import annotations

import math
import random
import unittest
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integrations.vllm_v1_caught_queue import CaughtKVFreeBlockQueue  # noqa: E402
from tests.test_vllm_adapter import MockKVCacheBlock  # noqa: E402


def _pearson_r_r2(xs: list[float], ys: list[float]) -> tuple[float, float]:
    n = len(xs)
    if n < 2:
        return 0.0, 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return 0.0, 0.0
    r = num / (dx * dy)
    return r, r * r


def _mi_bits(xs: list[int], ys: list[int]) -> float:
    n = len(xs)
    if n == 0:
        return 0.0
    cx, cy, cxy = Counter(xs), Counter(ys), Counter(zip(xs, ys))
    return sum((nxy / n) * math.log2((nxy / n) / ((cx[x] / n) * (cy[y] / n))) for (x, y), nxy in cxy.items())


def _replay_req(q: CaughtKVFreeBlockQueue, res: dict[int, MockKVCacheBlock], tid: int, req: list[int]) -> int:
    q.set_tenant(tid)
    miss, hits = [], []
    first_miss_idx = len(req)
    for d, h in enumerate(req):
        b = res.get(h)
        if b is not None:
            q.remove(b)
            hits.append(b)
        else:
            if not miss:
                first_miss_idx = d
            miss.append(h)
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
    q.sentinel_observe_request(tid, req[0], len(req), len(miss) > 0, first_miss_idx, False, req[-1])
    q.tick_dp_request(tid)
    return len(hits)


class TestSprint4Sentinel(unittest.TestCase):
    def _lib(self) -> Path:
        p = ROOT / "target" / "finalist_kv.dll"
        return p if p.exists() else ROOT / "target" / "finalist_kv.so"

    def test_1_zero_false_lock_on_4_honest_workloads(self) -> None:
        cap = 256
        q = CaughtKVFreeBlockQueue([MockKVCacheBlock(i) for i in range(cap)], self._lib(), total_blocks=cap, use_pyo3=True, mode="oblivious")
        workloads = {
            "honest-coding-agent": (101, [list(range(1000, 1012 + (i // 3))) for i in range(300)]),
            "honest-batch-etl": (102, [list(range(20000 + i * 16, 20000 + (i + 1) * 16)) for i in range(300)]),
            "honest-multi-doc-rag": (103, [[30000 + (i % 20) * 100 + k for k in range(8)] + [90000 + i * 2, 90001 + i * 2] for i in range(300)]),
            "honest-voice-agent": (104, [[40000 + (i % 2) * 50 + k for k in range(6)] for i in range(300)]),
        }
        for name, (tid, reqs) in workloads.items():
            q.set_tenant_policy(tid, 48, 160, 0, 64)
            res: dict[int, MockKVCacheBlock] = {}
            for r in reqs:
                _replay_req(q, res, tid, r)
        lt = q.get_lease_telemetry()
        self.assertEqual(lt["sentinel_locked_tenants"], 0)
        print("\n[Test 1 Zero False-Lock]")
        for name, (tid, _) in workloads.items():
            locked, reason, max_rep, max_mp, strikes = lt["sentinel_tenants"][tid]
            print(f"  {name:22s}: locked={locked} reason={reason} max_ev_reprobed={max_rep} mirror_pairs={max_mp} strikes={strikes}")
            self.assertFalse(locked)

    def test_2_adversarial_multiturn_burst_attack(self) -> None:
        cap = 256
        tid_att, tid_vic = 0xA77, 0xF1C
        rng = random.Random(77)
        bursts = [rng.choice([0, 4, 8, 12, 16]) for _ in range(30)]
        probes = [[10000 + m * 20 + k for k in range(15)] for m in range(14)]  # 210 blocks

        print("\n[Test 2 Multi-Turn Burst Attack]")
        for label, mode in [("observe", "observe"), ("elastic_no_dp", "dp_lease"), ("dp_lease", "dp_lease"), ("oblivious", "oblivious")]:
            q = CaughtKVFreeBlockQueue([MockKVCacheBlock(i) for i in range(cap)], self._lib(), total_blocks=cap, use_pyo3=True, mode=mode)
            if label == "elastic_no_dp":
                q.set_tenant_policy(tid_att, 48, 160, 0, 104)
                q.set_tenant_policy(tid_vic, 48, 160, 0, 104)
                q.configure_dp_lease(
                    epoch_min_ops=10, epoch_max_ops=10, epsilon_per_epoch=1e9,
                    max_total_epsilon=1e12, delta_max=1.0, lease_quantum=1,
                    max_step_delta=128, decoy_drop_prob=0.0, scratch_reserve=48,
                    noise_floor=0.0, epoch_vote_cap=1e9, rng_seed=42,
                )
            elif label in ("dp_lease", "oblivious"):
                q.set_tenant_policy(tid_att, 48, 160, 0, 104)
                q.set_tenant_policy(tid_vic, 48, 160, 0, 104)
                q.configure_dp_lease(
                    epoch_min_ops=12, epoch_max_ops=18, epsilon_per_epoch=0.40,
                    max_total_epsilon=100.0, delta_max=1.0, lease_quantum=8,
                    max_step_delta=128, decoy_drop_prob=0.15, scratch_reserve=48,
                    noise_floor=1.6, epoch_vote_cap=4.0, rng_seed=42,
                )

            res: dict[int, MockKVCacheBlock] = {}
            att_misses: list[int] = []
            lock_round: int | None = None
            cold = 80000
            for r_idx, b_turns in enumerate(bursts):
                for p in probes:
                    _replay_req(q, res, tid_att, p)
                    if lock_round is None and q.get_lease_telemetry().get("sentinel_locked_tenants", 0) > 0:
                        lock_round = r_idx
                for _ in range(b_turns):
                    v_req = list(range(cold, cold + 16))
                    cold += 16
                    _replay_req(q, res, tid_vic, v_req)
                q.set_tenant(tid_att)
                att_misses.append(sum(1 for p in reversed(probes) if any(h not in res for h in p)))

            _, r2_all = _pearson_r_r2([float(b) for b in bursts], [float(m) for m in att_misses])
            post_start = (lock_round + 1) if lock_round is not None else len(bursts)
            _, r2_post = _pearson_r_r2([float(b) for b in bursts[post_start:]], [float(m) for m in att_misses[post_start:]])
            mi_post = _mi_bits(bursts[post_start:], att_misses[post_start:])
            lt = q.get_lease_telemetry()
            print(
                f"  {label:14s}: R2_all={r2_all:.3f} R2_post={r2_post:.3f} MI_post={mi_post:.3f} "
                f"lock_round={lock_round} sync={lt['sync_cross_tenant_evictions']} emerg={lt['emergency_cross_evictions']}"
            )
            if label == "oblivious":
                self.assertIsNotNone(lock_round)
                self.assertLessEqual(lock_round, 3)
                self.assertEqual(r2_post, 0.0)
                self.assertEqual(mi_post, 0.0)

    def test_3_single_prompt_under_oblivious(self) -> None:
        cap = 320
        tid_att, tid_vic = 0xA77, 0xF1C
        rng = random.Random(123)
        secrets = [rng.choice([0, 32, 64, 96, 128]) for _ in range(30)]
        probes = [[10000 + m * 20 + k for k in range(15)] for m in range(20)]
        q = CaughtKVFreeBlockQueue([MockKVCacheBlock(i) for i in range(cap)], self._lib(), total_blocks=cap, use_pyo3=True, mode="oblivious")
        q.set_tenant_policy(tid_att, 48, 160, 0, 96)
        q.set_tenant_policy(tid_vic, 48, 160, 0, 96)
        q.configure_dp_lease(
            epoch_min_ops=12, epoch_max_ops=18, epsilon_per_epoch=0.5,
            max_total_epsilon=100.0, delta_max=1.0, lease_quantum=8,
            max_step_delta=128, decoy_drop_prob=0.15, scratch_reserve=128,
            noise_floor=3.0, rng_seed=42,
        )
        res: dict[int, MockKVCacheBlock] = {}
        att_misses: list[int] = []
        lock_round: int | None = None
        cold = 90000
        for r_idx, l_sec in enumerate(secrets):
            for p in probes:
                _replay_req(q, res, tid_att, p)
                if lock_round is None and q.get_lease_telemetry().get("sentinel_locked_tenants", 0) > 0:
                    lock_round = r_idx
            if l_sec > 0:
                _replay_req(q, res, tid_vic, list(range(cold, cold + l_sec)))
                cold += l_sec
            att_misses.append(sum(1 for p in reversed(probes) if any(h not in res for h in p)))
        post_start = (lock_round + 1) if lock_round is not None else len(secrets)
        _, r2_post = _pearson_r_r2([float(s) for s in secrets[post_start:]], [float(m) for m in att_misses[post_start:]])
        print(f"\n[Test 3 Single-Prompt oblivious] lock_round={lock_round} R2_post={r2_post:.3f}")
        self.assertIsNotNone(lock_round)
        self.assertLessEqual(lock_round, 3)
        self.assertEqual(r2_post, 0.0)

    def test_4_unified_config_utility_under_oblivious(self) -> None:
        cap = 256
        tid_a, tid_b = 0xAA, 0xBB
        reqs: list[tuple[int, list[int]]] = []
        for phase in range(4):
            tid = tid_a if phase % 2 == 0 else tid_b
            base_off = 1000 if tid == tid_a else 5000
            for i in range(100):
                p = base_off + (i % 10) * 14
                reqs.append((tid, list(range(p, p + 14))))

        hits_by_mode: dict[str, float] = {}
        for mode in ("observe", "strict_lease", "oblivious"):
            q = CaughtKVFreeBlockQueue([MockKVCacheBlock(i) for i in range(cap)], self._lib(), total_blocks=cap, use_pyo3=True, mode=mode)
            if mode == "strict_lease":
                q.set_tenant_policy(tid_a, 104, 104, 0, 104)
                q.set_tenant_policy(tid_b, 104, 104, 0, 104)
            elif mode == "oblivious":
                q.set_tenant_policy(tid_a, 48, 160, 0, 104)
                q.set_tenant_policy(tid_b, 48, 160, 0, 104)
                q.configure_dp_lease(
                    epoch_min_ops=12, epoch_max_ops=18, epsilon_per_epoch=0.40,
                    max_total_epsilon=100.0, delta_max=1.0, lease_quantum=8,
                    max_step_delta=128, decoy_drop_prob=0.15, scratch_reserve=48,
                    noise_floor=1.6, epoch_vote_cap=4.0, rng_seed=42,
                )
            res: dict[int, MockKVCacheBlock] = {}
            hits_tot = req_tot = 0
            for tid, r in reqs:
                req_tot += len(r)
                hits_tot += _replay_req(q, res, tid, r)
            hits_by_mode[mode] = (hits_tot * 100.0) / req_tot
            if mode == "oblivious":
                self.assertEqual(q.get_lease_telemetry()["sentinel_locked_tenants"], 0)
        print(
            f"\n[Test 4 Unified Utility] observe={hits_by_mode['observe']:.2f}% | "
            f"strict_lease={hits_by_mode['strict_lease']:.2f}% | oblivious={hits_by_mode['oblivious']:.2f}% "
            f"(retained={hits_by_mode['oblivious']*100/hits_by_mode['observe']:.1f}%)"
        )
        self.assertGreaterEqual(hits_by_mode["oblivious"], 0.85 * hits_by_mode["observe"])

    def test_5_adaptive_shuffled_order_spy(self) -> None:
        cap = 256
        tid_att, tid_vic = 0xA77, 0xF1C
        rng = random.Random(99)
        bursts = [rng.choice([0, 4, 8, 12, 16]) for _ in range(25)]
        probes = [[10000 + m * 20 + k for k in range(15)] for m in range(14)]

        q = CaughtKVFreeBlockQueue([MockKVCacheBlock(i) for i in range(cap)], self._lib(), total_blocks=cap, use_pyo3=True, mode="oblivious")
        q.set_tenant_policy(tid_att, 48, 160, 0, 104)
        q.set_tenant_policy(tid_vic, 48, 160, 0, 104)
        q.configure_dp_lease(
            epoch_min_ops=12, epoch_max_ops=18, epsilon_per_epoch=0.5,
            max_total_epsilon=100.0, delta_max=1.0, lease_quantum=8,
            max_step_delta=128, decoy_drop_prob=0.15, scratch_reserve=48,
            noise_floor=3.0, rng_seed=42,
        )

        res: dict[int, MockKVCacheBlock] = {}
        att_misses: list[int] = []
        lock_round: int | None = None
        cold = 85000
        for r_idx, b_turns in enumerate(bursts):
            shuffled = list(probes)
            rng.shuffle(shuffled)
            for p in shuffled:
                _replay_req(q, res, tid_att, p)
                if lock_round is None and q.get_lease_telemetry().get("sentinel_locked_tenants", 0) > 0:
                    lock_round = r_idx
            for _ in range(b_turns):
                v_req = list(range(cold, cold + 16))
                cold += 16
                _replay_req(q, res, tid_vic, v_req)
            q.set_tenant(tid_att)
            att_misses.append(sum(1 for p in probes if any(h not in res for h in p)))

        post_start = (lock_round + 1) if lock_round is not None else len(bursts)
        _, r2_post = _pearson_r_r2([float(b) for b in bursts[post_start:]], [float(m) for m in att_misses[post_start:]])
        mi_post = _mi_bits(bursts[post_start:], att_misses[post_start:])
        lt = q.get_lease_telemetry()
        reason = lt["sentinel_tenants"][tid_att][1]
        print(f"\n[Test 5 Adaptive Shuffled Spy] lock_round={lock_round} reason={reason} R2_post={r2_post:.3f} MI_post={mi_post:.3f}")
        self.assertIsNotNone(lock_round)
        self.assertLessEqual(lock_round, 4)
        self.assertEqual(r2_post, 0.0)
        self.assertEqual(mi_post, 0.0)

    def test_5b_forward_only_cyclic_spy_zero_mirror_pairs(self) -> None:
        cap = 256
        tid_att, tid_vic = 0xA77, 0xF1C
        rng = random.Random(101)
        bursts = [rng.choice([0, 4, 8, 12, 16]) for _ in range(25)]
        probes = [[10000 + m * 20 + k for k in range(15)] for m in range(14)]

        q = CaughtKVFreeBlockQueue([MockKVCacheBlock(i) for i in range(cap)], self._lib(), total_blocks=cap, use_pyo3=True, mode="oblivious")
        q.set_tenant_policy(tid_att, 48, 160, 0, 104)
        q.set_tenant_policy(tid_vic, 48, 160, 0, 104)
        q.configure_dp_lease(
            epoch_min_ops=12, epoch_max_ops=18, epsilon_per_epoch=0.5,
            max_total_epsilon=100.0, delta_max=1.0, lease_quantum=8,
            max_step_delta=128, decoy_drop_prob=0.15, scratch_reserve=48,
            noise_floor=3.0, rng_seed=42,
        )

        res: dict[int, MockKVCacheBlock] = {}
        att_misses: list[int] = []
        lock_round: int | None = None
        cold = 86000
        for r_idx, b_turns in enumerate(bursts):
            # Forward-only cyclic: 0 -> 1 -> ... -> 13 (zero mirror pairs)
            for p in probes:
                _replay_req(q, res, tid_att, p)
                if lock_round is None and q.get_lease_telemetry().get("sentinel_locked_tenants", 0) > 0:
                    lock_round = r_idx
            for _ in range(b_turns):
                v_req = list(range(cold, cold + 16))
                cold += 16
                _replay_req(q, res, tid_vic, v_req)
            q.set_tenant(tid_att)
            att_misses.append(sum(1 for p in probes if any(h not in res for h in p)))

        post_start = (lock_round + 1) if lock_round is not None else len(bursts)
        _, r2_post = _pearson_r_r2([float(b) for b in bursts[post_start:]], [float(m) for m in att_misses[post_start:]])
        mi_post = _mi_bits(bursts[post_start:], att_misses[post_start:])
        lt = q.get_lease_telemetry()
        _, reason, _, mirror_pairs, _ = lt["sentinel_tenants"][tid_att]
        print(f"\n[Test 5b Forward-Only Cyclic] lock_round={lock_round} reason={reason} mirror_pairs={mirror_pairs} R2_post={r2_post:.3f} MI_post={mi_post:.3f}")
        self.assertIsNotNone(lock_round)
        self.assertLessEqual(lock_round, 4)
        self.assertEqual(reason, "track2_persistent_churn")
        self.assertEqual(mirror_pairs, 0)
        self.assertEqual(r2_post, 0.0)
        self.assertEqual(mi_post, 0.0)


if __name__ == "__main__":
    unittest.main()
