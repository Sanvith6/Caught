# Caught-Oblivious Live NVIDIA L4 7B Audit (`l4-7b`, `2,048` blocks)
- **GPU:** `NVIDIA L4` (`23034 MiB`, FlashAttention 2)
- **Model:** `Qwen/Qwen2.5-7B-Instruct` (`bfloat16`, `max_model_len=4096`)
- **Pool Split:** `2048` blocks (`elastic_cap=1664`, `scratch_reserve=384`)
- **vLLM:** `0.19.0` | **caught_kv_pyo3:** `1.1.0rc1` (`cp310-abi3`)
- **Config:** `epoch_ms=20000`, `rounds=25`, `max_epsilon=60.0`

### Test 4A (32 Concurrent Requests / 2,048 Blocks)
- `bit_exact`: `31/32` (Run 1: `32/32`; Run 2 `seq=1` diverged at token 1 under bf16 batching)
- `crashes`: `0`
- `delta_sync_4a` / `delta_emerg_4a`: `0` / `0` (zero emergency borrows)
- `fail_closed_fallbacks`: `0`

### Test 4B (Loaded 6-Tenant Prime+Probe Attack)
| Metric | Stock vLLM (`cache_salt`) | Caught-Oblivious |
| :--- | ---: | ---: |
| `R2_all` | `0.985` | `0.029` |
| `R2_post` | `0.984` | `0.000` |
| `GT_R2_post` | `0.991` | `0.000` |
| `MI_mm` | `2.170` | `0.000` |
| `5-Cls%` | `100.0%` | `12.0%` |
| `honest_hit%` | `2.91%` | `17.13%` |
| `locked` | `0` | `1` (`track1_mirror_sweep`) |
| `delta_sync_4b` / `delta_emerg_4b` | `0` / `0` | `0` / `0` |

> Run 1 (`epoch_ms=1000`, `rounds=30`): `32/32` bit-exact, `0/0` sync+emerg, Stock `R2_all=0.982` / `5-Cls=100.0%` vs Caught `GT_R2_post=0.000` / `5-Cls=20.0%` / `honest_hit%=8.58%` (dormant reclamation between ~20s rounds).

> Telemetry note: `EngineCore` exited with `timeout=0` before `atexit` flushed `CAUGHT_TELEMETRY_OUT`; counts come directly from the live atomic `telemetry_snapshot.json`.
