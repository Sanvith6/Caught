// Phase 1 Finalist: Ghost-aware SIEVE with binary PageMeta and no sequential bypass.
fn candidate_admit(state: &mut PolicyState, ctx: AccessContext) -> bool {
    true
}

fn candidate_on_hit(
    state: &mut PolicyState,
    meta: &mut PageMeta,
    ctx: AccessContext,
) -> bool {
    if *meta < 1 {
        *meta = 1;
    }
    false
}

fn candidate_on_insert(
    state: &mut PolicyState,
    meta: &mut PageMeta,
    ctx: AccessContext,
) {
    if ctx.ghost_hit {
        *meta = 1;
    } else {
        *meta = 0;
    }
}

fn candidate_victim_step(state: &mut PolicyState, meta: &mut PageMeta) -> bool {
    if *meta == 0 {
        true
    } else {
        *meta = (*meta).saturating_sub(1);
        false
    }
}
