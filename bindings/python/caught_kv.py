"""Zero-dependency Python ctypes C-ABI bridge for Caught-KV compiled policies."""

from __future__ import annotations

import ctypes
from pathlib import Path


class PolicyState(ctypes.Structure):
    _fields_ = [("regs", ctypes.c_uint64 * 8)]


class AccessContext(ctypes.Structure):
    _fields_ = [
        ("ghost_hit", ctypes.c_bool),
        ("ghost_age_bucket", ctypes.c_uint8),
        ("is_sequential", ctypes.c_bool),
        ("stride_run", ctypes.c_uint8),
        ("fill_ratio_pct", ctypes.c_uint8),
        ("prefix_depth", ctypes.c_uint16),
        ("prompt_blocks", ctypes.c_uint16),
        ("prefill_cost_bucket", ctypes.c_uint8),
    ]


class CaughtKvPolicy:
    """Drop-in ctypes wrapper around a compiled Caught-KV .dll/.so."""

    def __init__(self, library_path: str | Path) -> None:
        self.lib = ctypes.CDLL(str(Path(library_path).resolve()))
        self.state = PolicyState()

        self._admit = self.lib.admit
        self._admit.argtypes = [ctypes.POINTER(PolicyState), AccessContext]
        self._admit.restype = ctypes.c_uint8

        self._on_hit = self.lib.on_hit
        self._on_hit.argtypes = [ctypes.POINTER(PolicyState), ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint8, AccessContext]
        self._on_hit.restype = None

        self._on_insert = self.lib.on_insert
        self._on_insert.argtypes = [ctypes.POINTER(PolicyState), ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint8, AccessContext]
        self._on_insert.restype = None

        self._small_step = self.lib.small_step
        self._small_step.argtypes = [ctypes.POINTER(PolicyState), ctypes.POINTER(ctypes.c_uint64)]
        self._small_step.restype = ctypes.c_uint8

        self._main_step = self.lib.main_step
        self._main_step.argtypes = [ctypes.POINTER(PolicyState), ctypes.POINTER(ctypes.c_uint64)]
        self._main_step.restype = ctypes.c_uint8

    def admit(self, ctx: AccessContext) -> int:
        return int(self._admit(ctypes.byref(self.state), ctx))

    def on_hit(self, meta: ctypes.c_uint64, tier: int, ctx: AccessContext) -> None:
        self._on_hit(ctypes.byref(self.state), ctypes.byref(meta), tier, ctx)

    def on_insert(self, meta: ctypes.c_uint64, tier: int, ctx: AccessContext) -> None:
        self._on_insert(ctypes.byref(self.state), ctypes.byref(meta), tier, ctx)

    def small_step(self, meta: ctypes.c_uint64) -> int:
        return int(self._small_step(ctypes.byref(self.state), ctypes.byref(meta)))

    def main_step(self, meta: ctypes.c_uint64) -> int:
        return int(self._main_step(ctypes.byref(self.state), ctypes.byref(meta)))


def _self_test() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    pol = CaughtKvPolicy(root / "target/finalist_kv.dll")
    ctx_ghost = AccessContext(ghost_hit=True, fill_ratio_pct=100, prefix_depth=10, prompt_blocks=16)
    ctx_tail = AccessContext(ghost_hit=False, fill_ratio_pct=99, prefix_depth=15, prompt_blocks=16)
    ctx_root = AccessContext(ghost_hit=False, fill_ratio_pct=99, prefix_depth=0, prompt_blocks=16)
    assert pol.admit(ctx_ghost) == 2, "ghost_hit should admit to Main (2)"
    assert pol.state.regs[7] == 5, "finalist_kv sets regs[7] = 5"
    assert pol.admit(ctx_tail) == 0, "deep unseen tail at 99% fill should bypass (0)"
    assert pol.admit(ctx_root) == 1, "root block should admit to Small (1)"

    meta = ctypes.c_uint64(0)
    pol.on_insert(meta, 1, ctx_root)
    assert meta.value == 0
    pol.on_hit(meta, 1, ctx_root)
    assert meta.value == 1
    assert pol.small_step(meta) == 0, "meta=1 should evict from Small (0)"
    pol.on_hit(meta, 1, ctx_root)
    assert meta.value == 2
    assert pol.small_step(meta) == 1, "meta=2 should promote from Small (1)"
    assert pol.main_step(meta) == 1 and meta.value == 1, "meta=2 in Main should decrement & reinsert (1)"
    assert pol.main_step(meta) == 0, "meta=1 in Main should evict (0)"
    print("PYTHON_CTYPES_BRIDGE_TEST: PASS")


if __name__ == "__main__":
    _self_test()
