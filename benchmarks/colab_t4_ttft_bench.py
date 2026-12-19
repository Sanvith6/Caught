"""Colab T4 3-way A/B/C benchmark under default VLLM_ENABLE_V1_MULTIPROCESSING=1."""

from __future__ import annotations

import json
import os
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_mooncake_prompts(kvbin_path: Path, offset: int = 0, max_requests: int = 200, tokens_per_block: int = 64) -> tuple[list[list[int]], int]:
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


def run_single_arm(mode: str, num_gpu_blocks: int) -> dict[str, float]:
    from vllm import LLM, SamplingParams

    kvbin = ROOT / "target/cost_asymmetric_200.kvbin"
    prompts, _ = load_mooncake_prompts(kvbin, offset=0, max_requests=200, tokens_per_block=64)
    sampling = SamplingParams(max_tokens=1, temperature=0.0)

    llm = LLM(
        model="Qwen/Qwen2.5-1.5B-Instruct",
        dtype="half",
        enable_prefix_caching=True,
        num_gpu_blocks_override=num_gpu_blocks,
        enforce_eager=True,
        gpu_memory_utilization=0.45,
    )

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


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "--arm":
        mode = sys.argv[2]
        res = run_single_arm(mode, num_gpu_blocks=360)
        print(f"RESULT_JSON:{mode}:{json.dumps(res)}", flush=True)
        if len(sys.argv) >= 5 and sys.argv[3] == "--out-json":
            Path(sys.argv[4]).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return

    results: dict[str, dict[str, float]] = {}
    for mode, env_extra in [
        ("stock", {}),
        ("arc", {"CAUGHT_ARC_BENCH": "1"}),
        ("caught", {"CAUGHT_POLICY": "1", "CAUGHT_KV_POLICY_PATH": str(ROOT / "target/libpolicy.so")}),
    ]:
        env = os.environ.copy()
        env["VLLM_USE_V1"] = "1"
        env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
        env["PYTHONPATH"] = str(ROOT)
        env.pop("CAUGHT_POLICY", None)
        env.pop("CAUGHT_ARC_BENCH", None)
        env.update(env_extra)
        proc = subprocess.run(
            [sys.executable, __file__, "--arm", mode],
            env=env,
            text=True,
            capture_output=False,
            check=True,
        )
        _ = proc

    # Note: results are printed directly by each arm's RESULT_JSON line.


if __name__ == "__main__":
    main()
