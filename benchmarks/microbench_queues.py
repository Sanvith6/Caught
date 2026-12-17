"""4-way CPU microbenchmark replaying target/scan_pollution_200.kvbin (100x loop)."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import struct
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.arc_baseline_queue import PurePythonARCFreeBlockQueue  # noqa: E402
from integrations.vllm_v1_caught_queue import CaughtKVFreeBlockQueue  # noqa: E402


@dataclass
class MockBlock:
    block_id: int
    block_hash: int | None = None


class StockLRUQueue:
    def __init__(self, blocks: list[MockBlock]) -> None:
        self.q: OrderedDict[int, MockBlock] = OrderedDict((b.block_id, b) for b in blocks)

    def append_n(self, blocks: list[MockBlock]) -> None:
        for b in blocks:
            self.q[b.block_id] = b

    def popleft_n(self, n: int) -> list[MockBlock]:
        return [self.q.popitem(last=False)[1] for _ in range(n)]

    def remove(self, block: MockBlock) -> None:
        self.q.pop(block.block_id, None)


def load_kvbin_requests(path: Path) -> list[list[int]]:
    data = path.read_bytes()
    reqs: list[list[int]] = []
    pos = 12
    while pos + 20 <= len(data):
        _, _, _, n_blocks = struct.unpack_from("<QIII", data, pos)
        pos += 20
        blocks = list(struct.unpack_from(f"<{n_blocks}Q", data, pos))
        pos += 8 * n_blocks
        # Expand 64-token blocks to 4x 16-token blocks
        expanded = []
        for b in blocks:
            for sub in range(4):
                expanded.append((b << 2) | sub)
        reqs.append(expanded)
    return reqs


def replay(queue_factory, reqs: list[list[int]], cap: int, loops: int):
    t0 = time.perf_counter()
    total_blocks_req = 0
    total_hits = 0
    last_q = None
    for _ in range(loops):
        blocks = [MockBlock(block_id=i) for i in range(cap)]
        q = queue_factory(blocks)
        resident: dict[int, MockBlock] = {}
        for req in reqs:
            total_blocks_req += len(req)
            miss_hashes = []
            hit_blocks = []
            for h in req:
                blk = resident.get(h)
                if blk is not None:
                    total_hits += 1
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
    return us_per_req, hit_rate, last_q


def main() -> None:
    reqs = load_kvbin_requests(ROOT / "target" / "scan_pollution_200.kvbin")
    cap = 680
    loops = 100
    lib_path = ROOT / "target" / "finalist_kv.dll"
    if not lib_path.exists():
        lib_path = ROOT / "target" / "finalist_kv.so"

    lru_us, lru_hit, _ = replay(lambda b: StockLRUQueue(b), reqs, cap, loops)
    arc_us, arc_hit, _ = replay(lambda b: PurePythonARCFreeBlockQueue(b, total_blocks=cap), reqs, cap, loops)
    ct_us, ct_hit, _ = replay(
        lambda b: CaughtKVFreeBlockQueue(b, lib_path, total_blocks=cap, use_pyo3=False), reqs, cap, loops
    )
    py_us, py_hit, py_q = replay(
        lambda b: CaughtKVFreeBlockQueue(b, lib_path, total_blocks=cap, use_pyo3=True), reqs, cap, loops
    )

    print(f"Stock LRU:       {lru_us:8.2f} us/req | hit={lru_hit:5.2f}%")
    print(f"Python ARC:      {arc_us:8.2f} us/req | hit={arc_hit:5.2f}%")
    print(f"Caught (ctypes): {ct_us:8.2f} us/req | hit={ct_hit:5.2f}%")
    print(f"Caught (PyO3):   {py_us:8.2f} us/req | hit={py_hit:5.2f}% | speedup vs ctypes={ct_us/py_us:.2f}x")
    print(
        f"PyO3 Telemetry (single run): total_admits={py_q.total_admits}, "
        f"bypass_count={py_q.bypass_count}, ghost_hits={py_q.ghost_hits}, "
        f"small_promotions={py_q.small_promotions}"
    )


if __name__ == "__main__":
    main()
