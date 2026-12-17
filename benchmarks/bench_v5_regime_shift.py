"""Gate B: 3-Phase Regime-Shift Proof (220 requests, multi-tenant X-Ray + Autopilot)."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.arc_baseline_queue import PurePythonARCFreeBlockQueue  # noqa: E402
from benchmarks.microbench_queues import MockBlock, StockLRUQueue  # noqa: E402
from integrations.vllm_v1_caught_queue import CaughtKVFreeBlockQueue  # noqa: E402

TENANT_A = 0xA11CE
TENANT_B = 0xB0B


def build_workload() -> list[tuple[int, int, list[int]]]:
    reqs: list[tuple[int, int, list[int]]] = []
    # Phase 1 (Reqs 1-80): Fast-turn agent loop (4x 8-block prompts = 32 blocks < cap=64)
    for i in range(80):
        base = 1000 + (i % 4) * 8
        reqs.append((1, TENANT_A, list(range(base, base + 8))))

    # Phase 2 (Reqs 81-180): Noisy-neighbor + deep-prefix burst (cap=64)
    # tenant_a: 2 recurring 24-block prefixes (48 blocks); tenant_b: 20-block one-shot scans
    cold = 50000
    for i in range(100):
        if i % 2 == 0:
            base = 2000 + ((i // 2) % 2) * 24
            reqs.append((2, TENANT_A, list(range(base, base + 24))))
        else:
            reqs.append((2, TENANT_B, list(range(cold, cold + 20))))
            cold += 20

    # Phase 3 (Reqs 181-220): Silent prompt divergence at block 6 (token 96) with chained downstream hashes
    for i in range(40):
        pref = list(range(3000, 3006)) + [90000 + i * 100 + k for k in range(10)]
        reqs.append((3, TENANT_A, pref))
    return reqs


def run_arm(name: str, q, reqs: list[tuple[int, int, list[int]]]) -> dict[int, float]:
    res: dict[int, MockBlock] = {}
    phase_tot = {1: 0, 2: 0, 3: 0}
    phase_sav = {1: 0, 2: 0, 3: 0}
    for phase, tid, r in reqs:
        if hasattr(q, "set_tenant"):
            q.set_tenant(tid)
        miss, hits = [], []
        first_miss_h = None
        first_miss_idx = 0
        for d, h in enumerate(r):
            w = 2 * d + 1
            phase_tot[phase] += w
            blk = res.get(h)
            if blk is not None:
                phase_sav[phase] += w
                q.remove(blk)
                hits.append(blk)
            else:
                if first_miss_h is None:
                    first_miss_h = h
                    first_miss_idx = d
                miss.append(h)
        if hasattr(q, "record_request_attribution"):
            q.record_request_attribution(tid, r, first_miss_h, first_miss_idx, len(r))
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
    return {p: (phase_sav[p] * 100.0) / max(1, phase_tot[p]) for p in (1, 2, 3)}


def main() -> None:
    reqs = build_workload()
    cap = 64
    lib_path = ROOT / "target" / "finalist_kv.dll"
    if not lib_path.exists():
        lib_path = ROOT / "target" / "finalist_kv.so"

    lru_p = run_arm("Stock LRU", StockLRUQueue([MockBlock(i) for i in range(cap)]), reqs)
    arc_p = run_arm("Static ARC", PurePythonARCFreeBlockQueue([MockBlock(i) for i in range(cap)], total_blocks=cap), reqs)
    obs_q = CaughtKVFreeBlockQueue([MockBlock(i) for i in range(cap)], lib_path, total_blocks=cap, use_pyo3=True, mode="observe")
    obs_p = run_arm("Caught observe", obs_q, reqs)
    auto_q = CaughtKVFreeBlockQueue([MockBlock(i) for i in range(cap)], lib_path, total_blocks=cap, use_pyo3=True, mode="auto")
    auto_p = run_arm("Caught auto", auto_q, reqs)

    print("=== 3-Phase Regime-Shift FLOP_saved (%) ===")
    print(f"Stock LRU:      P1={lru_p[1]:5.2f}% | P2={lru_p[2]:5.2f}% | P3={lru_p[3]:5.2f}%")
    print(f"Static ARC:     P1={arc_p[1]:5.2f}% | P2={arc_p[2]:5.2f}% | P3={arc_p[3]:5.2f}%")
    print(f"Caught observe: P1={obs_p[1]:5.2f}% | P2={obs_p[2]:5.2f}% | P3={obs_p[3]:5.2f}%")
    print(f"Caught auto:    P1={auto_p[1]:5.2f}% | P2={auto_p[2]:5.2f}% | P3={auto_p[3]:5.2f}%")

    rep = auto_q.get_xray_report()
    print("\n=== Caught X-Ray Report (auto) ===")
    print(f"Active policy: {rep.get('active_policy')}, transitions={rep.get('transitions')}")
    for tid, td in rep.get("tenants", {}).items():
        tname = "tenant_a (coding-agent)" if tid == TENANT_A else "tenant_b (nightly-etl)"
        print(
            f"  {tname}: reqs={td['requests']} hit={td['hit_rate_pct']:.1f}% "
            f"wasted_flop={td['wasted_flop_pct']:.1f}% noisy_neighbor={td['evicted_noisy_neighbor']} "
            f"pressure={td['evicted_pressure']} cold={td['cold_start']} diverged={td['prompt_diverged']} "
            f"top_break_block={td['top_break_block']} top_evictor={td['top_evictor']}"
        )

    assert abs(auto_p[1] - lru_p[1]) <= 1.0, f"Phase 1 regret: auto={auto_p[1]:.2f}% vs lru={lru_p[1]:.2f}%"
    assert auto_p[2] > lru_p[2] and auto_p[2] > arc_p[2], f"Phase 2 failed: auto={auto_p[2]:.2f}% lru={lru_p[2]:.2f}% arc={arc_p[2]:.2f}%"
    print("REGIME_SHIFT_GATE: PASS")


if __name__ == "__main__":
    main()
