use caught_verifier::builder::build;
use caught_verifier::policy::candidate::{
    replay_with_diagnostics, AccessContext, CandidatePolicy, PageMeta, PolicyState,
};
use caught_verifier::policy::dynamic::DynamicPolicy;
use caught_verifier::trace::Trace;
use caught_verifier::validator::validate_source;
use std::path::PathBuf;
use std::process::Command;

fn seed() -> String {
    std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("policies/seed_v2.rs"))
        .expect("seed source")
        .replace("\r\n", "\n")
}

fn trace(keys: &[u64]) -> Trace {
    let mut bytes = Vec::new();
    for (timestamp, &key) in keys.iter().enumerate() {
        bytes.extend_from_slice(&(timestamp as u64).to_le_bytes());
        bytes.extend_from_slice(&key.to_le_bytes());
        bytes.extend_from_slice(&4096_u32.to_le_bytes());
        bytes.push(1);
    }
    Trace::from_bytes(&bytes).expect("valid trace")
}

#[test]
fn rejects_illegal_syntax_and_unbounded_constructs() {
    let valid = seed();
    assert!(validate_source(&valid).is_ok());
    let integer_match = valid.replacen(
        "        1\n",
        "        match ctx.stride_run { 0 => 1, _ => 0 }\n",
        1,
    );
    assert!(validate_source(&integer_match).is_ok());
    let boolean_match = valid.replacen(
        "        1\n",
        "        match ctx.ghost_hit { true => 1, _ => 0 }\n",
        1,
    );
    assert!(validate_source(&boolean_match).is_err());
    for bad in [
        "loop {}",
        "while true {}",
        "for x in 0..10 {}",
        "unsafe { *meta = 1; }",
        "println!(\"x\");",
        "let f = |x| x;",
        "core::hint::spin_loop();",
        "let x = state.regs[8];",
        "let x = 1 + 2;",
    ] {
        let candidate = valid.replace("*meta = 0;", &format!("{bad}\n    *meta = 0;"));
        assert!(validate_source(&candidate).is_err(), "accepted {bad}");
    }
    for bad in [
        "use core::mem;",
        "extern \"C\" { fn bad(); }",
        "static LEAK: u64 = 1;",
        "#![allow(unused)]",
    ] {
        assert!(
            validate_source(&format!("{bad}\n{valid}")).is_err(),
            "accepted {bad}"
        );
    }
}

struct NeverVictim;
impl CandidatePolicy for NeverVictim {
    fn admit(&mut self, _: &mut PolicyState, _: AccessContext) -> u8 {
        1
    }
    fn on_hit(&mut self, _: &mut PolicyState, _: &mut PageMeta, _: u8, _: AccessContext) {}
    fn on_insert(&mut self, _: &mut PolicyState, meta: &mut PageMeta, _: u8, _: AccessContext) {
        *meta = 1;
    }
    fn small_step(&mut self, _: &mut PolicyState, _: &mut PageMeta) -> u8 {
        1
    }
    fn main_step(&mut self, _: &mut PolicyState, _: &mut PageMeta) -> u8 {
        1
    }
}

#[test]
fn host_forces_victim_after_sixteen_probes() {
    let trace = trace(&(0..80).collect::<Vec<_>>());
    let (_, diagnostics) = replay_with_diagnostics(&trace, 32, &mut NeverVictim).expect("replay");
    assert_eq!(diagnostics.max_probes, 16);
    assert_eq!(diagnostics.forced_evictions, 48);
}

#[test]
fn seed_build_and_dynamic_eval_end_to_end() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let extension = if cfg!(windows) { "dll" } else { "so" };
    let output =
        root.join("target")
            .join(format!("budget-seed-{}.{}", std::process::id(), extension));
    let compile_time =
        build(&root.join("policies/seed_v2.rs"), &output).expect("seed must compile");
    println!(
        "seed rustc compile time: {:.3} ms (target <300 ms)",
        compile_time.as_secs_f64() * 1000.0
    );
    assert!(compile_time.as_nanos() > 0);
    let trace = trace(&[1, 2, 3, 4, 5, 1, 2, 6, 7, 8, 2, 3]);
    let mut loaded = DynamicPolicy::load(&output).expect("load cdylib");
    let (actual, diagnostics) =
        replay_with_diagnostics(&trace, 3, &mut loaded).expect("dynamic replay");
    assert_eq!(actual.misses, 11);
    assert!(diagnostics.max_probes <= 16);
    assert_eq!(diagnostics.hot_path_allocations, 0);

    let trace_path = root
        .join("target")
        .join(format!("budget-trace-{}.bin", std::process::id()));
    let mut bytes = Vec::new();
    for (timestamp, key) in [1_u64, 2, 3, 4, 5].into_iter().enumerate() {
        bytes.extend_from_slice(&(timestamp as u64).to_le_bytes());
        bytes.extend_from_slice(&key.to_le_bytes());
        bytes.extend_from_slice(&4096_u32.to_le_bytes());
        bytes.push(1);
    }
    std::fs::write(&trace_path, bytes).expect("write trace");
    let result = Command::new(env!("CARGO_BIN_EXE_verifier"))
        .args(["eval", "--policy"])
        .arg(&output)
        .arg("--trace")
        .arg(&trace_path)
        .output()
        .expect("run eval CLI");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(String::from_utf8_lossy(&result.stdout).contains("\"policy\":\"candidate\""));
}
