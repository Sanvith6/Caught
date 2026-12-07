"""Colab T4 A/B benchmark: Stock vLLM V1 vs. CaughtKVFreeBlockQueue on Mooncake."""

from __future__ import annotations

import statistics
import struct
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_mooncake_prompts(kvbin_path: Path, offset: int = 1500, max_requests: int = 500, tokens_per_block: int = 64) -> tuple[list[list[int]], int]:
    """Convert .kvbin block IDs into deterministic token-ID prompts."""
    data = kvbin_path.read_bytes()
    num_req = struct.unpack_from("<I", data, 4)[0]
    pos = 12
    prompts: list[list[int]] = []
    unique_blocks: set[int] = set()
    for idx in range(min(num_req, offset + max_requests)):
        n = struct.unpack_from("<I", data, pos + 16)[0]
        bids = struct.unpack_from(f"<{n}Q", data, pos + 20)
        pos += 20 + n * 8
        if idx < offset:
            continue
        unique_blocks.update(bids)
        tokens: list[int] = []
        for bid in bids:
            base = (bid % 400) * tokens_per_block + 100
            tokens.extend(range(base, base + tokens_per_block))
        prompts.append(tokens)
    return prompts, len(unique_blocks)


def build_linux_so(source: Path, out_so: Path) -> None:
    """Compile finalist_kv.rs into libpolicy.so on Linux."""
    if out_so.exists():
        return
    builder = ROOT / "target/release/policy-build"
    if builder.exists():
        subprocess.run([str(builder), "--source", str(source), "--out", str(out_so)], check=True)
        return
    raise FileNotFoundError("Build policy-build first: cargo build --release --bin policy-build")


def run_ab() -> None:
    import os
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams
    from benchmarks.arc_baseline_queue import PurePythonARCFreeBlockQueue
    from integrations.vllm_v1_caught_queue import CaughtKVFreeBlockQueue

    kvbin = ROOT / "target/scan_pollution_200.kvbin"
    prompts, unique_blocks = load_mooncake_prompts(kvbin, offset=0, max_requests=200, tokens_per_block=64)
    # 64 tokens/Mooncake-block = 4 vLLM 16-token blocks; 10% KV capacity (170 * 4 = 680 blocks)
    num_gpu_blocks = max(64, int(unique_blocks * 4 * 0.10))
    sampling = SamplingParams(max_tokens=1, temperature=0.0)
    queue_holder: list[object] = []

    def bench_engine(mode: str) -> dict[str, float]:
        import vllm.v1.core.block_pool as bp_mod
        import vllm.v1.core.kv_cache_utils as kcu
        if mode == "caught":
            so_path = ROOT / "target/libpolicy.so"
            build_linux_so(ROOT / "policies/finalist_kv.rs", so_path)
            def _make_q(blocks):
                q = CaughtKVFreeBlockQueue(blocks, so_path, total_blocks=len(blocks), use_pyo3=True)
                assert q._native is not None, "Expected native caught_kv_pyo3 backend, got ctypes fallback!"
                queue_holder.append(q)
                return q
            bp_mod.FreeKVCacheBlockQueue = _make_q
            kcu.FreeKVCacheBlockQueue = _make_q
        elif mode == "arc":
            def _make_arc(blocks):
                q = PurePythonARCFreeBlockQueue(blocks, total_blocks=len(blocks))
                queue_holder.append(q)
                return q
            bp_mod.FreeKVCacheBlockQueue = _make_arc
            kcu.FreeKVCacheBlockQueue = _make_arc

        llm = LLM(
            model="Qwen/Qwen2.5-1.5B-Instruct",
            dtype="half",
            enable_prefix_caching=True,
            num_gpu_blocks_override=num_gpu_blocks,
            enforce_eager=True,
            gpu_memory_utilization=0.45,
        )
        if mode in ("caught", "arc"):
            assert len(queue_holder) >= 1, f"Expected queue hook for {mode}"

        ttfts: list[float] = []
        total_prompt_tokens = 0
        total_cached_tokens = 0
        t_start = time.perf_counter()
        for idx, p in enumerate(prompts):
            total_prompt_tokens += len(p)
            t0 = time.perf_counter()
            outs = llm.generate([{"prompt_token_ids": p}], sampling, use_tqdm=False)
            ttfts.append((time.perf_counter() - t0) * 1000.0)
            if outs and getattr(outs[0], "num_cached_tokens", None) is not None:
                total_cached_tokens += int(outs[0].num_cached_tokens)
            if (idx + 1) % 25 == 0:
                print(f"[{mode}] {idx + 1}/{len(prompts)} done", flush=True)
        total_s = time.perf_counter() - t_start
        ttfts_sorted = sorted(ttfts)
        p95 = ttfts_sorted[int(0.95 * len(ttfts_sorted))]
        hit_rate = (total_cached_tokens / max(total_prompt_tokens, 1)) * 100.0
        return {
            "mean_ttft_ms": statistics.mean(ttfts),
            "p95_ttft_ms": p95,
            "total_prefill_s": total_s,
            "cached_tokens": total_cached_tokens,
            "prompt_tokens": total_prompt_tokens,
            "hit_rate_pct": hit_rate,
        }

    base = bench_engine("stock")
    arc = bench_engine("arc")
    cand = bench_engine("caught")
    arc_speedup = (base["total_prefill_s"] - arc["total_prefill_s"]) / base["total_prefill_s"] * 100.0
    cand_speedup = (base["total_prefill_s"] - cand["total_prefill_s"]) / base["total_prefill_s"] * 100.0
    print(f"Stock vLLM V1 (LRU): hit={base['hit_rate_pct']:.2f}% ({base['cached_tokens']}/{base['prompt_tokens']}), mean={base['mean_ttft_ms']:.2f} ms, p95={base['p95_ttft_ms']:.2f} ms, total={base['total_prefill_s']:.2f} s")
    print(f"Pure-Python ARC:     hit={arc['hit_rate_pct']:.2f}% ({arc['cached_tokens']}/{arc['prompt_tokens']}), mean={arc['mean_ttft_ms']:.2f} ms, p95={arc['p95_ttft_ms']:.2f} ms, total={arc['total_prefill_s']:.2f} s, speedup={arc_speedup:+.2f}%")
    print(f"Caught-PyO3 vLLM:    hit={cand['hit_rate_pct']:.2f}% ({cand['cached_tokens']}/{cand['prompt_tokens']}), mean={cand['mean_ttft_ms']:.2f} ms, p95={cand['p95_ttft_ms']:.2f} ms, total={cand['total_prefill_s']:.2f} s, speedup={cand_speedup:+.2f}%")
    if queue_holder:
        q = queue_holder[-1]
        print(f"Telemetry: total_admits={q.total_admits}, bypass_count={q.bypass_count}, ghost_hits={q.ghost_hits}, small_promotions={q.small_promotions}")


if __name__ == "__main__":
    run_ab()
