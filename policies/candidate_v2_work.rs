// Phase 2 Seed (v2): Canonical S3-FIFO on the 2-tier 5-function ABI.
fn candidate_admit(state: &mut PolicyState, ctx: AccessContext) -> u8 {
    if state.regs[7] == 0 {
        state.regs[7] = 10;
    }
    state.regs[0] = state.regs[0].wrapping_add(1);
    if ctx.ghost_hit && ctx.ghost_age_bucket <= 2 {
        state.regs[1] = state.regs[1].wrapping_add(1);
    }
    if state.regs[0] >= 128 {
        if state.regs[1].saturating_mul(10) >= state.regs[0].saturating_add(state.regs[2])
            && state.regs[7] < 30
        {
            state.regs[7] = state.regs[7].saturating_add(1);
        } else if state.regs[2] > state.regs[0] && state.regs[7] > 8 {
            state.regs[7] = state.regs[7].saturating_sub(1);
        }
        state.regs[0] = 0;
        state.regs[1] = 0;
        state.regs[2] = 0;
    }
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
    state.regs[2] = state.regs[2].wrapping_add(1);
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
    if *meta >= 2 {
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
