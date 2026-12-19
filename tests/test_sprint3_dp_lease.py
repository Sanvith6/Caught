"""Sprint 3 exit-gate tests: Utility (Test A) & Cross-Epoch Prime+Probe Privacy (Test B)."""

from __future__ import annotations

import math
import random
import time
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
    cx, cy, cxy = Counter(xs), Counter(ys), Counter(zip(xs, ys))
    return sum((nxy / n) * math.log2((nxy / n) / ((cx[x] / n) * (cy[y] / n))) for (x, y), nxy in cxy.items())


class TestSprint3DpLease(unittest.TestCase):
    def _lib(self) -> Path:
        p = ROOT / "target" / "finalist_kv.dll"
        return p if p.exists() else ROOT / "target" / "finalist_kv.so"

    def test_a_bursty_utility_retains_shared_hit_rate(self) -> None:
        cap = 192
        tid_a, tid_b = 0xAA, 0xBB
        # Phase-alternating workload: 400 requests (100 A-burst, 100 B-burst, 100 A-burst, 100 B-burst)
        # Each active tenant cycles through 10x 14-block prompts (140 blocks)
        reqs: list[tuple[int, list[int]]] = []
        for phase in range(4):
            tid = tid_a if phase % 2 == 0 else tid_b
            base_off = 1000 if tid == tid_a else 5000
            for i in range(100):
                p = base_off + (i % 10) * 14
                reqs.append((tid, list(range(p, p + 14))))

        results: dict[str, tuple[float, dict[str, object]]] = {}
        for mode in ("observe", "strict_lease", "dp_lease"):
            q = CaughtKVFreeBlockQueue([MockKVCacheBlock(i) for i in range(cap)], self._lib(), total_blocks=cap, use_pyo3=True, mode=mode)
            if mode == "strict_lease":
                q.set_tenant_policy(tid_a, 96, 96, 0, 96)
                q.set_tenant_policy(tid_b, 96, 96, 0, 96)
            elif mode == "dp_lease":
                q.set_tenant_policy(tid_a, 32, 160, 0, 96)
                q.set_tenant_policy(tid_b, 32, 160, 0, 96)
                q.configure_dp_lease(
                    epoch_min_ops=12,
                    epoch_max_ops=18,
                    epsilon_per_epoch=0.5,
                    max_total_epsilon=25.0,
                    delta_max=1.0,
                    lease_quantum=8,
                    max_step_delta=128,
                    decoy_drop_prob=0.15,
                    scratch_reserve=0,
                    noise_floor=3.0,
                    rng_seed=42,
                )
            res: dict[int, MockKVCacheBlock] = {}
            hits_tot = req_tot = 0
            for tid, r in reqs:
                q.set_tenant(tid)
                req_tot += len(r)
                miss, hits = [], []
                for h in r:
                    b = res.get(h)
                    if b is not None:
                        hits_tot += 1
                        q.remove(b)
                        hits.append(b)
                    else:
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
                q.tick_dp_request(tid)
            results[mode] = ((hits_tot * 100.0) / req_tot, q.get_lease_telemetry())

        obs_hit, _ = results["observe"]
        str_hit, _ = results["strict_lease"]
        dp_hit, dp_tel = results["dp_lease"]
        print(
            f"\n[Test A Utility] observe={obs_hit:.2f}% | strict_lease={str_hit:.2f}% | "
            f"dp_lease={dp_hit:.2f}% (retained={dp_hit*100/obs_hit:.1f}%, epochs={dp_tel['epochs_completed']}, eps={dp_tel['cumulative_epsilon']:.1f})"
        )
        self.assertGreater(dp_hit, str_hit + 5.0)
        self.assertGreaterEqual(dp_hit, 0.85 * obs_hit)

    def test_b_cross_epoch_prime_probe_suppression(self) -> None:
        cap = 320
        tid_att, tid_vic = 0xA77, 0xF1C
        rng = random.Random(123)
        secrets = [rng.choice([0, 32, 64, 96, 128]) for _ in range(60)]
        probes = [[10000 + m * 20 + k for k in range(15)] for m in range(20)]  # 300 blocks

        summary: dict[str, tuple[float, float, float, int, int]] = {}
        for label, mode in [("observe", "observe"), ("elastic_no_dp", "dp_lease"), ("dp_lease", "dp_lease")]:
            q = CaughtKVFreeBlockQueue([MockKVCacheBlock(i) for i in range(cap)], self._lib(), total_blocks=cap, use_pyo3=True, mode=mode)
            if label == "elastic_no_dp":
                q.set_tenant_policy(tid_att, 32, 160, 0, 96)
                q.set_tenant_policy(tid_vic, 32, 160, 0, 96)
                q.configure_dp_lease(
                    epoch_min_ops=10, epoch_max_ops=10, epsilon_per_epoch=1e9,
                    max_total_epsilon=1e12, delta_max=1.0, lease_quantum=1,
                    max_step_delta=128, decoy_drop_prob=0.0, scratch_reserve=128,
                    noise_floor=0.0, rng_seed=42,
                )
            elif label == "dp_lease":
                q.set_tenant_policy(tid_att, 32, 160, 0, 96)
                q.set_tenant_policy(tid_vic, 32, 160, 0, 96)
                q.configure_dp_lease(
                    epoch_min_ops=12, epoch_max_ops=18, epsilon_per_epoch=0.5,
                    max_total_epsilon=100.0, delta_max=1.0, lease_quantum=8,
                    max_step_delta=128, decoy_drop_prob=0.15, scratch_reserve=128,
                    noise_floor=3.0, rng_seed=42,
                )

            res: dict[int, MockKVCacheBlock] = {}
            att_misses: list[int] = []
            cold = 80000
            for l_sec in secrets:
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
                    q.tick_dp_request(tid_att)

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
                    q.tick_dp_request(tid_vic)

                q.set_tenant(tid_att)
                att_misses.append(sum(1 for p in reversed(probes) if any(h not in res for h in p)))

            r_val, r2_val = _pearson_r_r2([float(s) for s in secrets], [float(m) for m in att_misses])
            mi = _mi_bits(secrets, att_misses)
            nz = [(float(s), float(m)) for s, m in zip(secrets, att_misses) if s > 0]
            _, r2_nz = _pearson_r_r2([x for x, _ in nz], [y for _, y in nz])
            lt = q.get_lease_telemetry()
            sync_ev = int(lt.get("sync_cross_tenant_evictions", 0))
            emerg_ev = int(lt.get("emergency_cross_evictions", 0))
            summary[label] = (r_val, r2_val, mi, sync_ev, emerg_ev)
            print(f"[Test B Privacy] {label:14s}: r={r_val:+.3f} R2={r2_val:.3f} R2_nz={r2_nz:.3f} MI={mi:.2f}bits sync_cross={sync_ev} emerg={emerg_ev}")
            if label == "dp_lease":
                for cls in (0, 32, 64, 96, 128):
                    vals = [m for s, m in zip(secrets, att_misses) if s == cls]
                    print(f"  class L={cls:3d}: n={len(vals):2d} mean_misses={sum(vals)/len(vals):.2f}")

        _, r2_obs, _, _, _ = summary["observe"]
        _, r2_dp, _, sync_dp, emerg_dp = summary["dp_lease"]
        self.assertGreater(r2_obs, 0.70)
        self.assertEqual(sync_dp, 0)
        self.assertEqual(emerg_dp, 0)
        self.assertLessEqual(r2_dp, 0.15)


if __name__ == "__main__":
    unittest.main()
