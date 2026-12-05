// Iter 1: Cap meta at 2, ghost_hit insert at 1, faster victim turnover.
fn candidate_admit(state: &mut PolicyState, ctx: AccessContext) -> bool {
    state.regs[0] = state.regs[0].wrapping_add(1);
    if ctx.ghost_hit || ctx.fill_ratio_pct < 90 {
        true
    } else if ctx.is_sequential && ctx.stride_run >= 32 {
        state.regs[1] = state.regs[1].wrapping_add(1);
        false
    } else {
        true
    }
}

fn candidate_on_hit(
    state: &mut PolicyState,
    meta: &mut PageMeta,
    ctx: AccessContext,
) -> bool {
    state.regs[2] = state.regs[2].wrapping_add(1);
    if ctx.ghost_hit {
        state.regs[3] = state.regs[3].wrapping_add(1);
    }
    if *meta < 1 {
        *meta = 1;
    }
    ctx.ghost_hit
}

fn candidate_on_insert(
    state: &mut PolicyState,
    meta: &mut PageMeta,
    ctx: AccessContext,
) {
    state.regs[4] = state.regs[4].wrapping_add(1);
    if ctx.ghost_hit {
        *meta = 1;
    } else {
        *meta = 0;
    }
}

fn candidate_victim_step(state: &mut PolicyState, meta: &mut PageMeta) -> bool {
    state.regs[5] = state.regs[5].wrapping_add(1);
    if *meta == 0 {
        true
    } else {
        *meta = (*meta).saturating_sub(1);
        false
    }
}
