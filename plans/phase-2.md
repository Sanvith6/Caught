# Phase 2 Implementation Plan: 2-Tier (Small + Main + Ghost) O(1) Policy Discovery

## 1. Phase 1 Outcome & Holdout Retirement
- **Phase 1 Result:** `finalist_phase1.rs` (Ghost-SIEVE with binary `PageMeta` and no sequential bypass) passed Tier 2 CPU qualification on `w89` (`0.8093x`, `0.9758x`, `0.8223x` <= `1.20x` SIEVE) with zero hot-path allocations.
- **Locked Holdout (`w103`) Outcome:** Trailed S3-FIFO by `-0.70%` (1%), `-2.62%` (5%), and `-6.42%` (15%), failing the `>= 10%` discovery target. Single-ring eviction cannot match S3-FIFO's small-probation/main-protected separation.
- **Holdout Retirement:** `cloudphysics-w103` is **retired** from confirmatory holdout use. Phase 2 requires a fresh, unexamined holdout split before any confirmatory claim.

## 2. Phase 2 2-Tier Contract
- **Host Queues:** Two host-owned FIFO/ring queues (`Small` probation + `Main` protected) plus a bounded `Ghost` ring.
- **Dynamic Probation Sizing:** Policy may set target `Small` percentage via `state.regs[7]`, clamped by the host to `[5, 40]` (defaulting to `10` when `0`).
- **5-Function `#![no_std]` C-ABI:**
  1. `candidate_admit(state: &mut PolicyState, ctx: AccessContext) -> u8` (`0` = Bypass, `1` = InsertSmall, `2` = InsertMain)
  2. `candidate_on_hit(state: &mut PolicyState, meta: &mut PageMeta, tier: u8, ctx: AccessContext)` (in-place metadata update only, zero queue movement)
  3. `candidate_on_insert(state: &mut PolicyState, meta: &mut PageMeta, tier: u8, ctx: AccessContext)`
  4. `candidate_small_step(state: &mut PolicyState, meta: &mut PageMeta) -> u8` (`0` = Evict to Ghost, `1` = Promote to Main)
  5. `candidate_main_step(state: &mut PolicyState, meta: &mut PageMeta) -> u8` (`0` = Evict, `1` = Reinsert in Main, `2` = Demote to Small)
- **Safety & Budgets:** Retain `syn` AST whitelist, zero hot-path allocations, 16-probe cap per eviction, 64-byte `PolicyState`, and 32-entry direct-mapped stream tracker.
