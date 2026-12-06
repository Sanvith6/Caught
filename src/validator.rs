use quote::ToTokens;
use std::collections::HashSet;
use syn::{BinOp, Expr, Item, Lit, Pat, Stmt, UnOp};

const MAX_SOURCE_BYTES: usize = 8_192;
const MAX_NODES: usize = 256;
const MAX_DEPTH: usize = 12;

pub fn validate_source(source: &str) -> Result<(), String> {
    if source.len() > MAX_SOURCE_BYTES {
        return Err("policy source exceeds 8192 bytes".into());
    }
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.shebang.is_some() || !file.attrs.is_empty() || file.items.len() != 5 {
        return Err("policy must contain exactly five functions".into());
    }
    let expected = [
        "fn candidate_admit(state: &mut PolicyState, ctx: AccessContext) -> u8",
        "fn candidate_on_hit(state: &mut PolicyState, meta: &mut PageMeta, tier: u8, ctx: AccessContext)",
        "fn candidate_on_insert(state: &mut PolicyState, meta: &mut PageMeta, tier: u8, ctx: AccessContext)",
        "fn candidate_small_step(state: &mut PolicyState, meta: &mut PageMeta) -> u8",
        "fn candidate_main_step(state: &mut PolicyState, meta: &mut PageMeta) -> u8",
    ];
    let mut seen = HashSet::new();
    let mut nodes = 0;
    for item in file.items {
        let Item::Fn(function) = item else {
            return Err("only functions are allowed".into());
        };
        if !function.attrs.is_empty() || !matches!(function.vis, syn::Visibility::Inherited) {
            return Err("attributes and visibility are forbidden".into());
        }
        let signature = function
            .sig
            .to_token_stream()
            .to_string()
            .replace(",)", ")")
            .replace(", )", ")")
            .replace(" )", ")");
        if !expected.iter().any(|s| {
            syn::parse_str::<syn::Signature>(s).is_ok_and(|sig| {
                sig.to_token_stream()
                    .to_string()
                    .replace(",)", ")")
                    .replace(", )", ")")
                    .replace(" )", ")")
                    == signature
            })
        }) {
            return Err(format!("unexpected function signature: {signature}"));
        }
        if !seen.insert(function.sig.ident.to_string()) {
            return Err("duplicate policy function".into());
        }
        let mut names = HashSet::from(["state".to_owned(), "meta".to_owned(), "ctx".to_owned()]);
        check_block(&function.block, &mut names, &mut nodes, 0)?;
    }
    if seen.len() != expected.len() {
        return Err("missing policy function".into());
    }
    Ok(())
}

fn count(nodes: &mut usize, depth: usize) -> Result<(), String> {
    *nodes += 1;
    if *nodes > MAX_NODES || depth > MAX_DEPTH {
        return Err("policy AST budget exceeded".into());
    }
    Ok(())
}

fn check_block(
    block: &syn::Block,
    names: &mut HashSet<String>,
    nodes: &mut usize,
    depth: usize,
) -> Result<(), String> {
    count(nodes, depth)?;
    if block.stmts.len() > 24 {
        return Err("too many statements in block".into());
    }
    for statement in &block.stmts {
        match statement {
            Stmt::Local(local) => {
                if !local.attrs.is_empty() {
                    return Err("attributes are forbidden".into());
                }
                let Pat::Ident(binding) = &local.pat else {
                    return Err("only simple let bindings are allowed".into());
                };
                if binding.by_ref.is_some() || binding.subpat.is_some() {
                    return Err("ref and destructuring bindings are forbidden".into());
                }
                let name = binding.ident.to_string();
                if names.contains(&name) || name == "self" || name == "Self" {
                    return Err("binding shadowing is forbidden".into());
                }
                let Some(init) = &local.init else {
                    return Err("let must have an initializer".into());
                };
                if init.diverge.is_some() {
                    return Err("let-else is forbidden".into());
                }
                check_expr(&init.expr, names, nodes, depth + 1)?;
                names.insert(name);
            }
            Stmt::Expr(expr, _) => check_expr(expr, names, nodes, depth + 1)?,
            Stmt::Item(_) | Stmt::Macro(_) => {
                return Err("nested items and macros are forbidden".into())
            }
        }
    }
    Ok(())
}

fn path_name(expr: &Expr) -> Option<String> {
    let Expr::Path(path) = expr else { return None };
    if path.qself.is_some() || path.path.leading_colon.is_some() || path.path.segments.len() != 1 {
        return None;
    }
    Some(path.path.segments[0].ident.to_string())
}

fn check_expr(
    expr: &Expr,
    names: &mut HashSet<String>,
    nodes: &mut usize,
    depth: usize,
) -> Result<(), String> {
    count(nodes, depth)?;
    match expr {
        Expr::Lit(lit) => match &lit.lit {
            Lit::Bool(_) => Ok(()),
            Lit::Int(value) if value.base10_parse::<u64>().is_ok_and(|v| v <= 65_535) => Ok(()),
            _ => Err("literal must be a bounded integer or bool".into()),
        },
        Expr::Path(_) if path_name(expr).is_some_and(|name| names.contains(&name)) => Ok(()),
        Expr::Field(field) => {
            let base = path_name(&field.base).ok_or("field base must be state or ctx")?;
            let member = field.member.to_token_stream().to_string();
            let allowed = (base == "state" && member == "regs")
                || (base == "ctx"
                    && matches!(
                        member.as_str(),
                        "ghost_hit"
                            | "ghost_age_bucket"
                            | "is_sequential"
                            | "stride_run"
                            | "fill_ratio_pct"
                            | "prefix_depth"
                            | "prompt_blocks"
                            | "prefill_cost_bucket"
                    ));
            if allowed {
                Ok(())
            } else {
                Err("field is not on the policy interface".into())
            }
        }
        Expr::Index(index) => {
            if !matches!(&*index.expr, Expr::Field(field) if path_name(&field.base).as_deref() == Some("state") && field.member.to_token_stream().to_string() == "regs")
            {
                return Err("only state.regs may be indexed".into());
            }
            if !matches!(&*index.index, Expr::Lit(lit) if matches!(&lit.lit, Lit::Int(v) if v.base10_parse::<usize>().is_ok_and(|n| n < 8)))
            {
                return Err("register index must be a literal from 0 to 7".into());
            }
            Ok(())
        }
        Expr::Unary(unary) => {
            if matches!(unary.op, UnOp::Deref(_))
                && path_name(&unary.expr).as_deref() != Some("meta")
            {
                return Err("only PageMeta may be dereferenced".into());
            }
            if !matches!(unary.op, UnOp::Not(_) | UnOp::Deref(_)) {
                return Err("unary operator forbidden".into());
            }
            check_expr(&unary.expr, names, nodes, depth + 1)
        }
        Expr::Binary(binary) => {
            if !matches!(
                binary.op,
                BinOp::And(_)
                    | BinOp::Or(_)
                    | BinOp::BitAnd(_)
                    | BinOp::BitOr(_)
                    | BinOp::BitXor(_)
                    | BinOp::Shl(_)
                    | BinOp::Shr(_)
                    | BinOp::Eq(_)
                    | BinOp::Ne(_)
                    | BinOp::Lt(_)
                    | BinOp::Le(_)
                    | BinOp::Gt(_)
                    | BinOp::Ge(_)
            ) {
                return Err("operator forbidden; use wrapping or saturating arithmetic".into());
            }
            check_expr(&binary.left, names, nodes, depth + 1)?;
            check_expr(&binary.right, names, nodes, depth + 1)
        }
        Expr::MethodCall(call) => {
            if !matches!(
                call.method.to_string().as_str(),
                "wrapping_add"
                    | "wrapping_sub"
                    | "wrapping_mul"
                    | "saturating_add"
                    | "saturating_sub"
                    | "saturating_mul"
            ) || call.args.len() != 1
                || !call.turbofish.is_none()
            {
                return Err("method call forbidden".into());
            }
            check_expr(&call.receiver, names, nodes, depth + 1)?;
            check_expr(&call.args[0], names, nodes, depth + 1)
        }
        Expr::Assign(assign) => {
            if !matches!(&*assign.left, Expr::Unary(u) if matches!(u.op, UnOp::Deref(_)) && path_name(&u.expr).as_deref() == Some("meta"))
                && !matches!(&*assign.left, Expr::Index(_))
            {
                return Err("assignment target must be PageMeta or PolicyState register".into());
            }
            check_expr(&assign.left, names, nodes, depth + 1)?;
            check_expr(&assign.right, names, nodes, depth + 1)
        }
        Expr::If(branch) => {
            check_expr(&branch.cond, names, nodes, depth + 1)?;
            let mut then_names = names.clone();
            check_block(&branch.then_branch, &mut then_names, nodes, depth + 1)?;
            if let Some((_, otherwise)) = &branch.else_branch {
                let mut else_names = names.clone();
                check_expr(otherwise, &mut else_names, nodes, depth + 1)?;
            }
            Ok(())
        }
        Expr::Match(matched) => {
            if matched.arms.len() > 16 {
                return Err("too many match arms".into());
            }
            check_expr(&matched.expr, names, nodes, depth + 1)?;
            for arm in &matched.arms {
                if !arm.attrs.is_empty()
                    || arm.guard.is_some()
                    || !matches!(
                        &arm.pat,
                        Pat::Wild(_)
                            | Pat::Lit(syn::ExprLit {
                                lit: Lit::Int(_),
                                ..
                            })
                    )
                {
                    return Err("match pattern must be an integer or wildcard".into());
                }
                if let Pat::Lit(lit) = &arm.pat {
                    check_expr(&Expr::Lit(lit.clone()), names, nodes, depth + 1)?;
                }
                let mut arm_names = names.clone();
                check_expr(&arm.body, &mut arm_names, nodes, depth + 1)?;
            }
            Ok(())
        }
        Expr::Block(block) => {
            let mut block_names = names.clone();
            check_block(&block.block, &mut block_names, nodes, depth + 1)
        }
        Expr::Paren(inner) => check_expr(&inner.expr, names, nodes, depth + 1),
        Expr::Group(inner) => check_expr(&inner.expr, names, nodes, depth + 1),
        Expr::Return(ret) => {
            if let Some(value) = &ret.expr {
                check_expr(value, names, nodes, depth + 1)?;
            }
            Ok(())
        }
        _ => Err("expression is outside the positive AST whitelist".into()),
    }
}
