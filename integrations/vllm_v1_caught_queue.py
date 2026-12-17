"""Drop-in replacement for vLLM V1 FreeKVCacheBlockQueue backed by Caught-KV."""

from __future__ import annotations

import ctypes
from collections import OrderedDict, deque
from pathlib import Path
import sys
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "bindings" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "bindings" / "python"))

from caught_kv import AccessContext, CaughtKvPolicy  # noqa: E402

try:
    from caught_kv_pyo3 import NativeCaughtQueue  # type: ignore
except ImportError:
    NativeCaughtQueue = None


def _hash_u64(bhash: object) -> int | None:
    if bhash is None:
        return None
    if isinstance(bhash, int):
        return bhash & 0xFFFFFFFFFFFFFFFF
    return hash(bhash) & 0xFFFFFFFFFFFFFFFF


class CaughtKVFreeBlockQueue:
    """Drop-in replacement for vLLM V1's FreeKVCacheBlockQueue."""

    def __init__(
        self,
        blocks: Iterable[object],
        library_path: str | Path,
        total_blocks: int | None = None,
        use_pyo3: bool = True,
        small_pct_override: int | None = None,
        mode: str = "shield",
    ) -> None:
        init_blocks = list(blocks)
        self.total_blocks = total_blocks if total_blocks is not None else max(len(init_blocks), 1)
        self._native = None

        if use_pyo3 and NativeCaughtQueue is not None:
            self._blocks_by_id: dict[int, object] = {blk.block_id: blk for blk in init_blocks}
            self._native = NativeCaughtQueue(
                str(library_path),
                [blk.block_id for blk in init_blocks],
                self.total_blocks,
                small_pct_override,
                mode,
            )
            return

        self.policy = CaughtKvPolicy(library_path)
        self.ghost_cap = self.total_blocks
        self.bypass_q: deque[object] = deque()
        self.small_q: OrderedDict[int, object] = OrderedDict()
        self.main_q: OrderedDict[int, object] = OrderedDict()
        self.ghost_ring: OrderedDict[object, None] = OrderedDict()
        self.meta: dict[int, ctypes.c_uint64] = {}
        self.tier: dict[int, int] = {}
        self.resident_state: dict[object, tuple[ctypes.c_uint64, int]] = {}
        self.has_evicted = False
        self._total_admits = 0
        self._bypass_count = 0
        self._ghost_hits = 0
        self._small_promotions = 0

        for blk in init_blocks:
            self.bypass_q.append(blk)
            self.tier[blk.block_id] = 0

    @property
    def total_admits(self) -> int:
        return self._native.telemetry()[0] if self._native is not None else self._total_admits

    @property
    def bypass_count(self) -> int:
        return self._native.telemetry()[1] if self._native is not None else self._bypass_count

    @property
    def ghost_hits(self) -> int:
        return self._native.telemetry()[2] if self._native is not None else self._ghost_hits

    @property
    def small_promotions(self) -> int:
        return self._native.telemetry()[3] if self._native is not None else self._small_promotions

    @property
    def num_free_blocks(self) -> int:
        if self._native is not None:
            return self._native.num_free_blocks()
        return len(self.bypass_q) + len(self.small_q) + len(self.main_q)

    def _ctx(
        self,
        block: object,
        ghost_hit: bool,
        prefix_depth: int = 0,
        prompt_blocks: int = 0,
    ) -> AccessContext:
        fill_pct = 100 if self.has_evicted else min(100, (len(self.resident_state) * 100) // max(self.total_blocks, 1))
        cost_bucket = min(3, (prefix_depth * 4) // max(prompt_blocks, 1)) if prompt_blocks > 0 else 0
        return AccessContext(
            ghost_hit=ghost_hit,
            ghost_age_bucket=0,
            is_sequential=True,
            stride_run=0,
            fill_ratio_pct=fill_pct,
            prefix_depth=min(65535, prefix_depth),
            prompt_blocks=min(65535, prompt_blocks),
            prefill_cost_bucket=cost_bucket,
        )

    def _record_ghost(self, bhash: object) -> None:
        if bhash is None or bhash in self.ghost_ring:
            return
        if len(self.ghost_ring) >= self.ghost_cap:
            self.ghost_ring.popitem(last=False)
        self.ghost_ring[bhash] = None

    def append(self, block: object, prefix_depth: int = 0, prompt_blocks: int = 0) -> None:
        if self._native is not None:
            bid = block.block_id
            self._blocks_by_id[bid] = block
            self._native.append_id(bid, _hash_u64(getattr(block, "block_hash", None)), prefix_depth, prompt_blocks)
            return

        bid = block.block_id
        bhash = getattr(block, "block_hash", None)
        if bhash is None:
            self.bypass_q.append(block)
            self.tier[bid] = 0
            return

        if bhash in self.resident_state:
            m, t = self.resident_state[bhash]
            self.meta[bid] = m
            self.tier[bid] = t
            if t == 2:
                self.main_q[bid] = block
            elif t == 1:
                self.small_q[bid] = block
            else:
                self.bypass_q.appendleft(block)
            return

        ghost_hit = bhash in self.ghost_ring
        if ghost_hit:
            del self.ghost_ring[bhash]
            self._ghost_hits += 1

        ctx = self._ctx(block, ghost_hit, prefix_depth, prompt_blocks)
        self._total_admits += 1
        admit_tier = self.policy.admit(ctx)
        if admit_tier == 0:
            self._bypass_count += 1
            self._record_ghost(bhash)
            self.bypass_q.appendleft(block)
            self.tier[bid] = 0
            return

        m = ctypes.c_uint64(0)
        if admit_tier == 2:
            self.main_q[bid] = block
            self.tier[bid] = 2
            self.resident_state[bhash] = (m, 2)
            self.policy.on_insert(m, 2, ctx)
        else:
            self.small_q[bid] = block
            self.tier[bid] = 1
            self.resident_state[bhash] = (m, 1)
            self.policy.on_insert(m, 1, ctx)
        self.meta[bid] = m

    def append_n(self, blocks: Iterable[object]) -> None:
        blist = list(blocks)
        if self._native is not None:
            ids = []
            hashes = []
            for blk in blist:
                bid = blk.block_id
                self._blocks_by_id[bid] = blk
                ids.append(bid)
                hashes.append(_hash_u64(getattr(blk, "block_hash", None)))
            self._native.append_n_ids(ids, hashes)
            return

        n = len(blist)
        for idx, blk in enumerate(blist):
            # vLLM frees in reverse order (leaf first), so depth = n - 1 - idx
            self.append(blk, prefix_depth=max(0, n - 1 - idx), prompt_blocks=n)

    def prepend_n(self, blocks: Iterable[object]) -> None:
        blist = list(blocks)
        if self._native is not None:
            ids = []
            for blk in blist:
                self._blocks_by_id[blk.block_id] = blk
                ids.append(blk.block_id)
            self._native.prepend_n_ids(ids)
            return
        for blk in reversed(blist):
            self.bypass_q.appendleft(blk)
            self.tier[blk.block_id] = 0

    def remove(self, block: object) -> None:
        if self._native is not None:
            self._native.remove_id(block.block_id, _hash_u64(getattr(block, "block_hash", None)))
            return

        bid = block.block_id
        t = self.tier.get(bid, 0)
        if t == 1 and bid in self.small_q:
            del self.small_q[bid]
            m = self.meta.setdefault(bid, ctypes.c_uint64(0))
            self.policy.on_hit(m, 1, self._ctx(block, False))
        elif t == 2 and bid in self.main_q:
            del self.main_q[bid]
            m = self.meta.setdefault(bid, ctypes.c_uint64(0))
            self.policy.on_hit(m, 2, self._ctx(block, False))
        else:
            self.bypass_q.remove(block)

    def popleft(self) -> object:
        if self._native is not None:
            return self._blocks_by_id[self._native.popleft_id()]

        if self.bypass_q:
            blk = self.bypass_q.popleft()
            self.tier.pop(blk.block_id, None)
            return blk

        small_pct = self.policy.state.regs[7]
        small_pct = 10 if small_pct == 0 else max(5, min(40, int(small_pct)))
        small_target = max(1, (self.total_blocks * small_pct) // 100)
        evict_small = bool(self.small_q) and (len(self.small_q) >= small_target or not self.main_q)

        last_blk = None
        last_from_small = False
        for _ in range(16):
            if evict_small and self.small_q:
                bid, blk = self.small_q.popitem(last=False)
                last_blk, last_from_small = blk, True
                m = self.meta.setdefault(bid, ctypes.c_uint64(0))
                if self.policy.small_step(m) == 1:
                    self._small_promotions += 1
                    m.value = 0
                    self.main_q[bid] = blk
                    self.tier[bid] = 2
                    bhash = getattr(blk, "block_hash", None)
                    if bhash is not None:
                        self.resident_state[bhash] = (m, 2)
                    if not self.small_q:
                        evict_small = False
                else:
                    self.has_evicted = True
                    bhash = getattr(blk, "block_hash", None)
                    self._record_ghost(bhash)
                    if bhash is not None:
                        self.resident_state.pop(bhash, None)
                    self.tier.pop(bid, None)
                    return blk
            elif self.main_q:
                bid, blk = self.main_q.popitem(last=False)
                last_blk, last_from_small = blk, False
                m = self.meta.setdefault(bid, ctypes.c_uint64(0))
                act = self.policy.main_step(m)
                if act == 1:
                    self.main_q[bid] = blk
                elif act == 2:
                    self.small_q[bid] = blk
                    self.tier[bid] = 1
                else:
                    self.has_evicted = True
                    bhash = getattr(blk, "block_hash", None)
                    if bhash is not None:
                        self.resident_state.pop(bhash, None)
                    self.tier.pop(bid, None)
                    return blk
            else:
                break

        if last_blk is not None:
            if last_from_small:
                self._record_ghost(getattr(last_blk, "block_hash", None))
            self.tier.pop(last_blk.block_id, None)
            return last_blk
        raise IndexError("popleft from empty CaughtKVFreeBlockQueue")

    def popleft_n(self, n: int) -> list[object]:
        if self._native is not None:
            return [self._blocks_by_id[bid] for bid in self._native.popleft_n_ids(n)]
        return [self.popleft() for _ in range(n)]

    def get_all_free_blocks(self) -> list[object]:
        if self._native is not None:
            return [self._blocks_by_id[bid] for bid in self._native.get_all_free_block_ids()]
        return list(self.bypass_q) + list(self.small_q.values()) + list(self.main_q.values())

    def set_tenant(self, tenant_id_hash: int) -> None:
        if self._native is not None:
            self._native.set_tenant(tenant_id_hash & 0xFFFFFFFFFFFFFFFF)

    def record_request_attribution(
        self,
        tenant_id_hash: int,
        block_hashes: list[int],
        first_miss_hash: int | None,
        first_miss_block_idx: int,
        prompt_blocks: int,
    ) -> None:
        if self._native is not None:
            self._native.record_request_attribution(
                tenant_id_hash & 0xFFFFFFFFFFFFFFFF,
                [h & 0xFFFFFFFFFFFFFFFF for h in block_hashes],
                (first_miss_hash & 0xFFFFFFFFFFFFFFFF) if first_miss_hash is not None else None,
                first_miss_block_idx,
                prompt_blocks,
            )

    def get_xray_report(self) -> dict[str, object]:
        if self._native is not None:
            return self._native.get_xray_report()
        return {}

    @property
    def active_policy_name(self) -> str:
        if self._native is not None:
            return self._native.active_policy_name()
        return "ctypes"

    def set_tenant_policy(
        self,
        tenant_hash: int,
        kv_min: int,
        kv_max: int,
        pin_prefix_blocks: int,
        lease_limit: int,
    ) -> None:
        if self._native is not None:
            self._native.set_tenant_policy(
                tenant_hash & 0xFFFFFFFFFFFFFFFF,
                kv_min,
                kv_max,
                pin_prefix_blocks,
                lease_limit,
            )

    def set_default_lease_mode(self, mode: str) -> None:
        if self._native is not None:
            self._native.set_default_lease_mode(mode)

    def get_lease_telemetry(self) -> dict[str, object]:
        if self._native is not None:
            return self._native.get_lease_telemetry()
        return {}

    def configure_dp_lease(self, **kwargs: object) -> None:
        if self._native is not None:
            self._native.configure_dp_lease(**kwargs)

    def tick_dp_request(self, tenant_hash: int) -> None:
        if self._native is not None:
            self._native.tick_dp_request(tenant_hash & 0xFFFFFFFFFFFFFFFF)

    def advance_epoch_clock(self, delta_units: int = 1) -> bool:
        if self._native is not None:
            return self._native.advance_epoch_clock(delta_units)
        return False

    def sentinel_observe_request(
        self,
        tenant_hash: int,
        root_hash: int,
        prompt_blocks: int,
        had_miss: bool = True,
        first_miss_block_idx: int = 0,
        hit_ghost_ring: bool = False,
        terminal_block_hash: int = 0,
    ) -> bool:
        if self._native is not None:
            return self._native.sentinel_observe_request(
                tenant_hash & 0xFFFFFFFFFFFFFFFF,
                root_hash & 0xFFFFFFFFFFFFFFFF,
                prompt_blocks,
                had_miss,
                first_miss_block_idx,
                hit_ghost_ring,
                terminal_block_hash & 0xFFFFFFFFFFFFFFFF,
            )
        return False
