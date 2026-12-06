use crate::validator::validate_source;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

const PREAMBLE: &str = r"#![no_std]
pub type PageMeta = u64;
#[repr(C)]
pub struct PolicyState { pub regs: [u64; 8] }
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AccessContext {
    pub ghost_hit: bool,
    pub ghost_age_bucket: u8,
    pub is_sequential: bool,
    pub stride_run: u8,
    pub fill_ratio_pct: u8,
    pub prefix_depth: u16,
    pub prompt_blocks: u16,
    pub prefill_cost_bucket: u8,
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! { loop { core::hint::spin_loop(); } }
";

const WRAPPERS: &str = r#"
#[no_mangle]
pub extern "C" fn admit(state: &mut PolicyState, ctx: AccessContext) -> u8 {
    candidate_admit(state, ctx)
}
#[no_mangle]
pub extern "C" fn on_hit(state: &mut PolicyState, meta: &mut PageMeta, tier: u8, ctx: AccessContext) {
    candidate_on_hit(state, meta, tier, ctx)
}
#[no_mangle]
pub extern "C" fn on_insert(state: &mut PolicyState, meta: &mut PageMeta, tier: u8, ctx: AccessContext) {
    candidate_on_insert(state, meta, tier, ctx)
}
#[no_mangle]
pub extern "C" fn small_step(state: &mut PolicyState, meta: &mut PageMeta) -> u8 {
    candidate_small_step(state, meta)
}
#[no_mangle]
pub extern "C" fn main_step(state: &mut PolicyState, meta: &mut PageMeta) -> u8 {
    candidate_main_step(state, meta)
}
"#;

pub fn build(source_path: &Path, output_path: &Path) -> Result<Duration, String> {
    let source = fs::read_to_string(source_path).map_err(|e| format!("read policy: {e}"))?;
    validate_source(&source)?;
    let parent = output_path.parent().ok_or("output path has no parent")?;
    fs::create_dir_all(parent).map_err(|e| format!("create output directory: {e}"))?;
    let generated_path = output_path.with_extension("generated.rs");
    fs::write(&generated_path, format!("{PREAMBLE}\n{source}\n{WRAPPERS}"))
        .map_err(|e| format!("write generated source: {e}"))?;
    let start = Instant::now();
    let mut child = Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
        .arg("--crate-type=cdylib")
        .arg("-O")
        .arg("--edition=2021")
        .arg("-C")
        .arg("panic=abort")
        .arg("--crate-name=candidate_policy")
        .arg(&generated_path)
        .arg("-o")
        .arg(output_path)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("launch rustc: {e}"))?;
    loop {
        if child
            .try_wait()
            .map_err(|e| format!("poll rustc: {e}"))?
            .is_some()
        {
            break;
        }
        if start.elapsed() > Duration::from_secs(10) {
            child
                .kill()
                .map_err(|e| format!("kill timed-out rustc: {e}"))?;
            child
                .wait()
                .map_err(|e| format!("reap timed-out rustc: {e}"))?;
            return Err("rustc exceeded 10-second compile limit".into());
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let result = child
        .wait_with_output()
        .map_err(|e| format!("collect rustc output: {e}"))?;
    let elapsed = start.elapsed();
    if !result.status.success() {
        return Err(format!(
            "rustc failed: {}",
            String::from_utf8_lossy(&result.stderr)
        ));
    }
    Ok(elapsed)
}
