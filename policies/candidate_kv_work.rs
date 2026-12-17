// Phase 3C Seed (KV): 2-tier Small/Main/Ghost baseline.
fn candidate_admit(state: &mut PolicyState, ctx: AccessContext) -> u8 {
    state.regs[7] = 5;
    if ctx.ghost_hit {
        2
    } else if ctx.fill_ratio_pct >= 98
        && ctx.prompt_blocks >= 8
        && ctx.prefix_depth.saturating_add(2) >= ctx.prompt_blocks
    {
        0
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
    if ctx.prefix_depth <= 2 {
        *meta = 1;
    } else {
        *meta = 0;
    }
}

fn candidate_small_step(state: &mut PolicyState, meta: &mut PageMeta) -> u8 {
    if *meta >= 2 {
        1
    } else {
        0
    }
}

fn candidate_main_step(state: &mut PolicyState, meta: &mut PageMeta) -> u8 {
    if *meta >= 2 {
        *meta = (*meta).saturating_sub(1);
        1
    } else {
        0
    }
}
