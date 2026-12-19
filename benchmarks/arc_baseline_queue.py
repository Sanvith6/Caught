"""Pure-Python ARC (T1/T2/B1/B2) baseline implementing FreeKVCacheBlockQueue."""

from __future__ import annotations

from collections import OrderedDict, deque
from typing import Iterable


class PurePythonARCFreeBlockQueue:
    """Standard Adaptive Replacement Cache (ARC) over vLLM V1's FreeKVCacheBlockQueue."""

    def __init__(self, blocks: Iterable[object], total_blocks: int | None = None) -> None:
        init_blocks = list(blocks)
        self.c = total_blocks if total_blocks is not None else max(len(init_blocks), 1)
        self.p = 0
        self.unhashed_q: deque[object] = deque(init_blocks)
        self.t1: OrderedDict[int, object] = OrderedDict()
        self.t2: OrderedDict[int, object] = OrderedDict()
        self.b1: OrderedDict[object, None] = OrderedDict()
        self.b2: OrderedDict[object, None] = OrderedDict()
        self.tier: dict[int, int] = {blk.block_id: 0 for blk in init_blocks}
        self.resident_tier: dict[object, int] = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self.unhashed_q) + len(self.t1) + len(self.t2)

    def _trim_ghost(self, ghost: OrderedDict[object, None]) -> None:
        while len(ghost) > self.c:
            ghost.popitem(last=False)

    def append(self, block: object) -> None:
        bid = block.block_id
        bhash = getattr(block, "block_hash", None)
        if bhash is None:
            self.unhashed_q.append(block)
            self.tier[bid] = 0
            return

        if bhash in self.resident_tier:
            t = self.resident_tier[bhash]
            self.tier[bid] = t
            if t == 2:
                self.t2[bid] = block
            else:
                self.t1[bid] = block
            return

        if bhash in self.b1:
            delta = 1 if len(self.b1) >= len(self.b2) else max(1, len(self.b2) // max(1, len(self.b1)))
            self.p = min(self.c, self.p + delta)
            del self.b1[bhash]
            self.t2[bid] = block
            self.tier[bid] = 2
            self.resident_tier[bhash] = 2
        elif bhash in self.b2:
            delta = 1 if len(self.b2) >= len(self.b1) else max(1, len(self.b1) // max(1, len(self.b2)))
            self.p = max(0, self.p - delta)
            del self.b2[bhash]
            self.t2[bid] = block
            self.tier[bid] = 2
            self.resident_tier[bhash] = 2
        else:
            self.t1[bid] = block
            self.tier[bid] = 1
            self.resident_tier[bhash] = 1

    def append_n(self, blocks: Iterable[object]) -> None:
        for blk in blocks:
            self.append(blk)

    def prepend_n(self, blocks: Iterable[object]) -> None:
        for blk in reversed(list(blocks)):
            self.unhashed_q.appendleft(blk)
            self.tier[blk.block_id] = 0

    def remove(self, block: object) -> None:
        bid = block.block_id
        t = self.tier.get(bid, 0)
        if t == 1 and bid in self.t1:
            del self.t1[bid]
            bhash = getattr(block, "block_hash", None)
            if bhash is not None:
                self.resident_tier[bhash] = 2
        elif t == 2 and bid in self.t2:
            del self.t2[bid]
        else:
            self.unhashed_q.remove(block)

    def popleft(self) -> object:
        if self.unhashed_q:
            blk = self.unhashed_q.popleft()
            self.tier.pop(blk.block_id, None)
            return blk

        evict_t1 = bool(self.t1) and (len(self.t1) > self.p or not self.t2)
        if evict_t1:
            bid, blk = self.t1.popitem(last=False)
            bhash = getattr(blk, "block_hash", None)
            if bhash is not None:
                self.resident_tier.pop(bhash, None)
                self.b1[bhash] = None
                self._trim_ghost(self.b1)
            self.tier.pop(bid, None)
            return blk
        if self.t2:
            bid, blk = self.t2.popitem(last=False)
            bhash = getattr(blk, "block_hash", None)
            if bhash is not None:
                self.resident_tier.pop(bhash, None)
                self.b2[bhash] = None
                self._trim_ghost(self.b2)
            self.tier.pop(bid, None)
            return blk
        raise IndexError("popleft from empty PurePythonARCFreeBlockQueue")

    def popleft_n(self, n: int) -> list[object]:
        return [self.popleft() for _ in range(n)]

    def get_all_free_blocks(self) -> list[object]:
        return list(self.unhashed_q) + list(self.t1.values()) + list(self.t2.values())
