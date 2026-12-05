// Phase 2 Seed (v2): Canonical S3-FIFO on the 2-tier 5-function ABI.
fn candidate_admit(state: &mut PolicyState, ctx: AccessContext) -> u8 {
    state.regs[7] = 11;
    if ctx.ghost_hit && ctx.ghost_age_bucket <= 2 {
        2
    } else {
        1
    }
}

fn candidate_on_hit(
    state: &mut PolicyState,
    meta: &mut PageMeta,
    tier: u8,
    ctx: AccessContext,
) {
    if *meta < 2 {
        *meta = (*meta).saturating_add(1);
    }
}

fn candidate_on_insert(
    state: &mut PolicyState,
    meta: &mut PageMeta,
    tier: u8,
    ctx: AccessContext,
) {
    *meta = 0;
}

fn candidate_small_step(state: &mut PolicyState, meta: &mut PageMeta) -> u8 {
    if *meta >= 1 {
        1
    } else {
        0
    }
}

fn candidate_main_step(state: &mut PolicyState, meta: &mut PageMeta) -> u8 {
    if *meta >= 1 {
        *meta = (*meta).saturating_sub(1);
        1
    } else {
        0
    }
}
