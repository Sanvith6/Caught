"""3-way local gate on target/cost_asymmetric_200.kvbin (quadratic FLOP-weighted + latency)."""

from __future__ import annotations

from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.arc_baseline_queue import PurePythonARCFreeBlockQueue  # noqa: E402
from benchmarks.microbench_queues import MockBlock, StockLRUQueue, load_kvbin_requests  # noqa: E402
from integrations.vllm_v1_caught_queue import CaughtKVFreeBlockQueue  # noqa: E402


def replay_flops(queue_factory, reqs: list[list[int]], cap: int, loops: int = 20):
    t0 = time.perf_counter()
    total_blocks_req = 0
    total_hits = 0
    total_flops = 0
    saved_flops = 0
    last_q = None
    for _ in range(loops):
        blocks = [MockBlock(block_id=i) for i in range(cap)]
        q = queue_factory(blocks)
        resident: dict[int, MockBlock] = {}
        for req in reqs:
            total_blocks_req += len(req)
            miss_hashes = []
            hit_blocks = []
            for d, h in enumerate(req):
                w = 2 * d + 1  # quadratic prefill FLOP weight: sum(2d+1) = L^2
                total_flops += w
                blk = resident.get(h)
                if blk is not None:
                    total_hits += 1
                    saved_flops += w
                    q.remove(blk)
                    hit_blocks.append(blk)
                else:
                    miss_hashes.append(h)
            if miss_hashes:
                evicted = q.popleft_n(len(miss_hashes))
                for blk, h in zip(evicted, miss_hashes):
                    if blk.block_hash is not None and resident.get(blk.block_hash) is blk:
                        del resident[blk.block_hash]
                    blk.block_hash = h
                    resident[h] = blk
                q.append_n(list(reversed(evicted)))
            if hit_blocks:
                q.append_n(list(reversed(hit_blocks)))
        last_q = q
    dt = time.perf_counter() - t0
    us_per_req = (dt * 1e6) / (len(reqs) * loops)
    hit_rate = (total_hits * 100.0) / max(1, total_blocks_req)
    flop_saved = (saved_flops * 100.0) / max(1, total_flops)
    return us_per_req, hit_rate, flop_saved, last_q


def main() -> None:
    reqs = load_kvbin_requests(ROOT / "target" / "cost_asymmetric_200.kvbin")
    cap = 360
    loops = 20
    lib_path = ROOT / "target" / "finalist_kv.dll"
    if not lib_path.exists():
        lib_path = ROOT / "target" / "finalist_kv.so"

    lru_us, lru_hit, lru_flop, _ = replay_flops(lambda b: StockLRUQueue(b), reqs, cap, loops)
    arc_us, arc_hit, arc_flop, _ = replay_flops(
        lambda b: PurePythonARCFreeBlockQueue(b, total_blocks=cap), reqs, cap, loops
    )
    py_us, py_hit, py_flop, py_q = replay_flops(
        lambda b: CaughtKVFreeBlockQueue(b, lib_path, total_blocks=cap, use_pyo3=True), reqs, cap, loops
    )

    print(f"Stock LRU:     {lru_us:7.2f} us/req | hit={lru_hit:5.2f}% | FLOP_saved={lru_flop:5.2f}%")
    print(f"Python ARC:    {arc_us:7.2f} us/req | hit={arc_hit:5.2f}% | FLOP_saved={arc_flop:5.2f}%")
    print(f"Caught (PyO3): {py_us:7.2f} us/req | hit={py_hit:5.2f}% | FLOP_saved={py_flop:5.2f}%")
    print(
        f"Telemetry: total_admits={py_q.total_admits}, bypass_count={py_q.bypass_count}, "
        f"ghost_hits={py_q.ghost_hits}, small_promotions={py_q.small_promotions}"
    )

    assert py_flop >= 30.0, f"Caught FLOP_saved ({py_flop:.2f}%) < 30%"
    assert py_flop - lru_flop >= 20.0, f"Caught - LRU ({py_flop - lru_flop:.2f} pp) < 20 pp"
    assert py_flop - arc_flop >= 20.0, f"Caught - ARC ({py_flop - arc_flop:.2f} pp) < 20 pp"
    assert py_us < 85.0, f"Caught latency ({py_us:.2f} us/req) >= 85 us/req"
    print("LOCAL_GATE: PASS")


if __name__ == "__main__":
    main()
