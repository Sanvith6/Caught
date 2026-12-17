#!/usr/bin/env bash
set -e
source ~/caught-venv/bin/activate
export PATH="$HOME/.cargo/bin:$PATH"
cd /mnt/c/project/Caught
cat << 'EOF' > target/libpolicy.rs
#![no_std]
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
EOF
cat policies/finalist_kv.rs >> target/libpolicy.rs
cat << 'EOF' >> target/libpolicy.rs
#[no_mangle]
pub extern "C" fn admit(state: &mut PolicyState, ctx: AccessContext) -> u8 { candidate_admit(state, ctx) }
#[no_mangle]
pub extern "C" fn on_hit(state: &mut PolicyState, meta: &mut PageMeta, tier: u8, ctx: AccessContext) { candidate_on_hit(state, meta, tier, ctx) }
#[no_mangle]
pub extern "C" fn on_insert(state: &mut PolicyState, meta: &mut PageMeta, tier: u8, ctx: AccessContext) { candidate_on_insert(state, meta, tier, ctx) }
#[no_mangle]
pub extern "C" fn small_step(state: &mut PolicyState, meta: &mut PageMeta) -> u8 { candidate_small_step(state, meta) }
#[no_mangle]
pub extern "C" fn main_step(state: &mut PolicyState, meta: &mut PageMeta) -> u8 { candidate_main_step(state, meta) }
EOF
rustc -C panic=abort --crate-type=cdylib -O --edition=2021 target/libpolicy.rs -o target/libpolicy.so
cd /mnt/c/project/Caught/crates/caught-kv-pyo3
maturin build --release
pip install -q --force-reinstall target/wheels/*.whl
cp ~/caught-venv/lib/python3.12/site-packages/caught_kv_pyo3/*.so /mnt/c/project/Caught/crates/caught-kv-pyo3/python/caught_kv_pyo3/
cd /mnt/c/project/Caught
export PYTHONPATH=/mnt/c/project/Caught:/mnt/c/project/Caught/crates/caught-kv-pyo3/python
export VLLM_USE_V1=1
export VLLM_ENABLE_V1_MULTIPROCESSING=1

echo "=== ARM 1: STOCK ==="
python benchmarks/colab_t4_v5_regime_bench.py --arm stock --out-json target/rtx_stock.json --model Qwen/Qwen2.5-1.5B-Instruct-AWQ --gpu-memory-utilization 0.75 --max-model-len 2048 --num-gpu-blocks 256

echo "=== ARM 2: ARC ==="
CAUGHT_ARC_BENCH=1 python benchmarks/colab_t4_v5_regime_bench.py --arm arc --out-json target/rtx_arc.json --model Qwen/Qwen2.5-1.5B-Instruct-AWQ --gpu-memory-utilization 0.75 --max-model-len 2048 --num-gpu-blocks 256

echo "=== ARM 3: CAUGHT-AUTO ==="
CAUGHT_MODE=auto CAUGHT_KV_POLICY_PATH=/mnt/c/project/Caught/target/libpolicy.so CAUGHT_REPORT_PATH=/mnt/c/project/Caught/target/rtx_xray_report.json python benchmarks/colab_t4_v5_regime_bench.py --arm caught-auto --out-json target/rtx_caught_auto.json --model Qwen/Qwen2.5-1.5B-Instruct-AWQ --gpu-memory-utilization 0.75 --max-model-len 2048 --num-gpu-blocks 256
