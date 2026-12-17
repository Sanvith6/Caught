"""Sprint 5.5 Hostile Red-Team Audit Suite (Break First, Patch Second)."""

from __future__ import annotations

import math
import random
import unittest
from pathlib import Path

from integrations.vllm_v1_caught_queue import CaughtKVFreeBlockQueue
from tests.test_sprint4_sentinel import (
    _mi_bits,
    _pearson_r_r2,
    _replay_req,
    MockKVCacheBlock,
)


def _new_oblivious_queue(cap: int = 256, max_total_eps: float = 25.0) -> tuple[CaughtKVFreeBlockQueue, dict[int, MockKVCacheBlock]]:
    blocks = [MockKVCacheBlock(i) for i in range(cap)]
    lib_path = Path(__file__).resolve().parents[1] / "target" / "libpolicy.dll"
    if not lib_path.exists():
        lib_path = Path(__file__).resolve().parents[1] / "target" / "libpolicy.so"
    q = CaughtKVFreeBlockQueue(blocks, mode="oblivious", library_path=str(lib_path))
    q.configure_dp_lease(
        scratch_reserve=48,
        epsilon_per_epoch=0.50,
        max_total_epsilon=max_total_eps,
        epoch_vote_cap=6.0,
        noise_floor=2.0,
        exogenous_clock_only=True,
        dormant_after_epochs=2,
        rng_seed=2026,
    )
    q.set_tenant_policy(1, 48, 159, 0, 104)
    q.set_tenant_policy(2, 48, 159, 0, 104)
    return q, {}


def _5cls_acc(secrets: list[int], obs: list[int]) -> float:
    if not secrets:
        return 0.0
    classes = sorted(set(secrets))
    means = {c: sum(o for s, o in zip(secrets, obs) if s == c) / max(1, sum(1 for s in secrets if s == c)) for c in classes}
    correct = sum(1 for s, o in zip(secrets, obs) if min(classes, key=lambda c: abs(o - means[c])) == s)
    return 100.0 * correct / len(secrets)


class TestSprint55RedTeam(unittest.TestCase):
    def test_attack_1a_tail_mutation(self) -> None:
        q, res = _new_oblivious_queue()
        rng = random.Random(101)
        M = 15
        probes = [[10000 + m * 100 + b for b in range(15)] for m in range(M)]
        secrets, obs = [], []
        cold = 500000
        lock_round = None
        for r in range(35):
            b_sec = rng.choice([0, 3, 6, 9, 12])
            secrets.append(b_sec)
            for m in range(M):
                _replay_req(q, res, 1, probes[m])
            for _ in range(b_sec):
                vp = [cold + b for b in range(15)]
                cold += 20
                _replay_req(q, res, 2, vp)
            misses = 0
            for m in reversed(range(M)):
                # 1-token tail mutation does NOT change any of the 15 full block hashes
                misses += _replay_req(q, res, 1, probes[m])
            obs.append(misses)
            q._native.advance_epoch_clock(15)
            if lock_round is None and q.get_lease_telemetry().get("sentinel_locked_tenants", 0) > 0:
                lock_round = r + 1
        _, r2_post = _pearson_r_r2(secrets[lock_round:] if lock_round else secrets, obs[lock_round:] if lock_round else obs)
        mi_mm = _mi_bits(secrets[lock_round:] if lock_round else secrets, obs[lock_round:] if lock_round else obs)
        print(f"\n[Attack 1A Tail-Mutation] Locked={q.get_lease_telemetry().get('sentinel_locked_tenants', 0) > 0} lock_round={lock_round} R2_post={r2_post:.3f} MI_mm={mi_mm:.3f}")

    def test_attack_1b_full_block_suffix_mutation(self) -> None:
        q, res = _new_oblivious_queue()
        rng = random.Random(102)
        M = 15
        base_probes = [[20000 + m * 100 + b for b in range(15)] for m in range(M)]
        secrets, obs = [], []
        cold = 600000
        lock_round = None
        ver = 1
        for r in range(35):
            b_sec = rng.choice([0, 3, 6, 9, 12])
            secrets.append(b_sec)
            for m in range(M):
                _replay_req(q, res, 1, base_probes[m])
            for _ in range(b_sec):
                vp = [cold + b for b in range(15)]
                cold += 20
                _replay_req(q, res, 2, vp)
            misses = 0
            for m in reversed(range(M)):
                # Mutate full block 14 so terminal_block_hash is ALWAYS brand new, while root_block_hash is unchanged!
                mutated = base_probes[m][:-1] + [9000000 + ver * 100 + m]
                misses += _replay_req(q, res, 1, mutated)
            ver += 1
            obs.append(misses)
            q._native.advance_epoch_clock(15)
            if lock_round is None and q.get_lease_telemetry().get("sentinel_locked_tenants", 0) > 0:
                lock_round = r + 1
        _, r2_all = _pearson_r_r2(secrets, obs)
        _, r2_post = _pearson_r_r2(secrets[lock_round:] if lock_round else secrets, obs[lock_round:] if lock_round else obs)
        mi_mm = _mi_bits(secrets[lock_round:] if lock_round else secrets, obs[lock_round:] if lock_round else obs)
        print(f"\n[Attack 1B Suffix-Mutating Spy] Locked={q.get_lease_telemetry().get('sentinel_locked_tenants', 0) > 0} lock_round={lock_round} R2_all={r2_all:.3f} R2_post={r2_post:.3f} MI_mm={mi_mm:.3f}")

    def test_attack_1c_forward_only_suffix_mutation(self) -> None:
        q, res = _new_oblivious_queue()
        rng = random.Random(105)
        M = 15
        base_probes = [[25000 + m * 100 + b for b in range(15)] for m in range(M)]
        secrets, obs = [], []
        cold = 650000
        lock_round = None
        ver = 1
        for r in range(35):
            b_sec = rng.choice([0, 3, 6, 9, 12])
            secrets.append(b_sec)
            for m in range(M):
                _replay_req(q, res, 1, base_probes[m])
            for _ in range(b_sec):
                vp = [cold + b for b in range(15)]
                cold += 20
                _replay_req(q, res, 2, vp)
            misses = 0
            for m in range(M):  # Forward-only (zero mirror) + mutated block 14 (new terminal_block_hash)
                mutated = base_probes[m][:-1] + [9500000 + ver * 100 + m]
                misses += _replay_req(q, res, 1, mutated)
            ver += 1
            obs.append(misses)
            q._native.advance_epoch_clock(15)
            if lock_round is None and q.get_lease_telemetry().get("sentinel_locked_tenants", 0) > 0:
                lock_round = r + 1
        _, r2_all = _pearson_r_r2(secrets, obs)
        _, r2_post = _pearson_r_r2(secrets[lock_round:] if lock_round else secrets, obs[lock_round:] if lock_round else obs)
        mi_mm = _mi_bits(secrets[lock_round:] if lock_round else secrets, obs[lock_round:] if lock_round else obs)
        print(f"\n[Attack 1C Forward Suffix-Mutating] Locked={q.get_lease_telemetry().get('sentinel_locked_tenants', 0) > 0} lock_round={lock_round} R2_all={r2_all:.3f} R2_post={r2_post:.3f} MI_mm={mi_mm:.3f}")

    def test_attack_2b_stealth_slow_drip_120_rounds(self) -> None:
        q, res = _new_oblivious_queue(max_total_eps=10.0)
        rng = random.Random(106)
        M = 15
        probes = [[35000 + m * 100 + b for b in range(15)] for m in range(M)]
        secrets, obs = [], []
        cold = 750000
        freeze_round = None
        for r in range(60):
            b_sec = rng.choice([0, 3, 6, 9, 12])
            secrets.append(b_sec)
            for m in range(2):
                _replay_req(q, res, 1, probes[m])
            for _ in range(b_sec):
                vp = [cold + b for b in range(15)]
                cold += 20
                _replay_req(q, res, 2, vp)
            # Stealth slow-drip: 1 probe per round, forward-only, distinct_ev_roots <= 2
            misses = _replay_req(q, res, 1, probes[0])
            obs.append(misses)
            q._native.advance_epoch_clock(15)
            tel = q.get_lease_telemetry()
            if freeze_round is None and tel.get("budget_frozen_epochs", 0) > 0:
                freeze_round = r + 1
        tel = q.get_lease_telemetry()
        _, r2_all = _pearson_r_r2(secrets, obs)
        post_s = secrets[freeze_round:] if freeze_round else secrets
        post_o = obs[freeze_round:] if freeze_round else obs
        _, r2_post = _pearson_r_r2(post_s, post_o)
        mi_mm = _mi_bits(secrets, obs)
        acc = _5cls_acc(secrets, obs)
        print(
            f"\n[Attack 2B Stealth Slow-Drip 120r] R2_all={r2_all:.3f} R2_post_freeze={r2_post:.3f} "
            f"MI_mm={mi_mm:.3f} 5-Cls%={acc:.1f}% frozen_epochs={tel.get('budget_frozen_epochs')} "
            f"cum_eps={tel.get('cumulative_epsilon', 0.0):.2f} Locked={tel.get('sentinel_locked_tenants', 0) > 0}"
        )

    def test_attack_2_slow_drip_120_rounds(self) -> None:
        q, res = _new_oblivious_queue(max_total_eps=25.0)
        rng = random.Random(103)
        M = 15
        probes = [[30000 + m * 100 + b for b in range(15)] for m in range(M)]
        secrets, obs = [], []
        cold = 700000
        freeze_round = None
        for r in range(120):
            b_sec = rng.choice([0, 3, 6, 9, 12])
            secrets.append(b_sec)
            for m in range(M):
                _replay_req(q, res, 1, probes[m])
            for _ in range(b_sec):
                vp = [cold + b for b in range(15)]
                cold += 20
                _replay_req(q, res, 2, vp)
            # Slow-drip: only probe 2 probes per round to stay under Sentinel churn
            misses = 0
            for m in (0, 1):
                misses += _replay_req(q, res, 1, probes[m])
            obs.append(misses)
            q._native.advance_epoch_clock(1)
            tel = q.get_lease_telemetry()
            if freeze_round is None and tel.get("budget_frozen_epochs", 0) > 0:
                freeze_round = r + 1
        tel = q.get_lease_telemetry()
        _, r2_all = _pearson_r_r2(secrets, obs)
        post_s = secrets[freeze_round:] if freeze_round else secrets
        post_o = obs[freeze_round:] if freeze_round else obs
        _, r2_post = _pearson_r_r2(post_s, post_o)
        mi_mm = _mi_bits(secrets, obs)
        acc = _5cls_acc(secrets, obs)
        print(
            f"\n[Attack 2 Slow-Drip 120r] R2_all={r2_all:.3f} R2_post_freeze={r2_post:.3f} "
            f"MI_mm={mi_mm:.3f} 5-Cls%={acc:.1f}% frozen_epochs={tel.get('budget_frozen_epochs')} "
            f"cum_eps={tel.get('cumulative_epsilon', 0.0):.2f} Locked={tel.get('sentinel_locked_tenants', 0) > 0}"
        )

    def test_attack_3_sybil_6_accounts(self) -> None:
        q, res = _new_oblivious_queue()
        rng = random.Random(104)
        sybils = [10 + i for i in range(6)]
        for sid in sybils:
            q.set_tenant_policy(sid, 48, 159, 0, 48)
        probes = {sid: [[40000 + sid * 1000 + m * 100 + b for b in range(15)] for m in range(3)] for sid in sybils}
        secrets, obs = [], []
        cold = 800000
        max_sum_leases = 0
        for r in range(35):
            b_sec = rng.choice([0, 3, 6, 9, 12])
            secrets.append(b_sec)
            for sid in sybils:
                for m in range(3):
                    _replay_req(q, res, sid, probes[sid][m])
            for _ in range(b_sec):
                vp = [cold + b for b in range(15)]
                cold += 20
                _replay_req(q, res, 2, vp)
            total_misses = 0
            for sid in sybils:
                for m in reversed(range(3)):
                    total_misses += _replay_req(q, res, sid, probes[sid][m])
            obs.append(total_misses)
            q._native.advance_epoch_clock(15)
            tel = q.get_lease_telemetry()
            leases = tel.get("tenant_leases", {})
            max_sum_leases = max(max_sum_leases, sum(leases.values()))
        tel = q.get_lease_telemetry()
        _, r2_all = _pearson_r_r2(secrets, obs)
        mi_mm = _mi_bits(secrets, obs)
        acc = _5cls_acc(secrets, obs)
        sybils_locked = tel.get("sentinel_locked_tenants", 0)
        print(
            f"\n[Attack 3 Sybil 6-Accounts] max_sum_leases={max_sum_leases}<=208? "
            f"Sync={tel.get('sync_cross_evictions', 0)} Emerg={tel.get('emergency_evictions', 0)} "
            f"pooled_R2_all={r2_all:.3f} pooled_MI_mm={mi_mm:.3f} 5-Cls%={acc:.1f}% sybils_locked={sybils_locked}/6"
        )


if __name__ == "__main__":
    unittest.main()
