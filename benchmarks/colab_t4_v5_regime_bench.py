"""Resilient per-arm 3-phase regime-shift benchmark for vLLM V1 on Colab T4."""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path


def build_prompts(tokenizer) -> list[tuple[int, str, str]]:
    """Build 3-phase real-token prompts:
    Phase 1 (1-30): Fast-turn coding-agent loop (4 short prompts, fits in 128 blocks).
    Phase 2 (31-90): Noisy-neighbor burst (coding-agent 24-block prefixes vs nightly-etl 20-block scans).
    Phase 3 (91-120): Silent prompt divergence at token ~96 (block 6) for coding-agent.
    """
    prompts: list[tuple[int, str, str]] = []
    # Phase 1: 4 short ~128-token prompts
    for i in range(30):
        slot = i % 4
        txt = (f"Agent turn {slot}: " + "def helper(x): return x + 1\n" * 16).strip()
        prompts.append((1, "coding-agent", txt))

    # Phase 2: 2 deep ~384-token prefixes vs 20-block (~320-token) one-shot ETL scans
    deep_bodies = [
        " ".join(f"repo_a_sym_{k}" for k in range(180)),
        " ".join(f"repo_b_sym_{k}" for k in range(180)),
    ]
    for i in range(60):
        if i % 2 == 0:
            prompts.append((2, "coding-agent", deep_bodies[(i // 2) % 2]))
        else:
            etl = " ".join(f"etl_row_{i}_{k}" for k in range(160))
            prompts.append((2, "nightly-etl", etl))

    # Phase 3: Silent prompt divergence around token 96 (block 6)
    prefix_head = " ".join(f"stable_sys_{k}" for k in range(48))  # ~96 tokens
    prefix_tail = " ".join(f"stable_ctx_{k}" for k in range(80))
    for i in range(30):
        txt = f"{prefix_head} ts_nonce_{i}_mutated {prefix_tail}"
        prompts.append((3, "coding-agent", txt))
    return prompts


def run_arm(
    mode: str,
    out_json: Path,
    model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    num_gpu_blocks: int = 160,
    gpu_memory_utilization: float = 0.45,
    max_model_len: int | None = None,
) -> None:
    from vllm import LLM, SamplingParams

    llm_kwargs: dict[str, object] = {
        "model": model,
        "dtype": "half",
        "enable_prefix_caching": True,
        "num_gpu_blocks_override": num_gpu_blocks,
        "enforce_eager": True,
        "gpu_memory_utilization": gpu_memory_utilization,
    }
    if max_model_len is not None:
        llm_kwargs["max_model_len"] = max_model_len

    llm = LLM(**llm_kwargs)
    tok = llm.get_tokenizer()
    prompts = build_prompts(tok)
    sampling = SamplingParams(max_tokens=1, temperature=0.0)

    # 5-request untimed warmup
    for w_idx in range(5):
        llm.generate([{"prompt": f"warmup prompt {w_idx}", "cache_salt": "warmup"}], sampling, use_tqdm=False)

    phase_ttfts: dict[int, list[float]] = {1: [], 2: [], 3: []}
    phase_prompt_toks: dict[int, int] = {1: 0, 2: 0, 3: 0}
    phase_cached_toks: dict[int, int] = {1: 0, 2: 0, 3: 0}

    t_all = time.perf_counter()
    for idx, (phase, salt, text) in enumerate(prompts):
        t0 = time.perf_counter()
        outs = llm.generate([{"prompt": text, "cache_salt": salt}], sampling, use_tqdm=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        phase_ttfts[phase].append(dt_ms)
        if outs:
            pt = len(getattr(outs[0], "prompt_token_ids", []) or [])
            ct = int(getattr(outs[0], "num_cached_tokens", 0) or 0)
            phase_prompt_toks[phase] += pt
            phase_cached_toks[phase] += ct
        if (idx + 1) % 30 == 0:
            print(f"[{mode}] {idx + 1}/{len(prompts)} done", flush=True)
    total_s = time.perf_counter() - t_all

    def _stats(ttfts: list[float], pt: int, ct: int) -> dict[str, float]:
        s = sorted(ttfts)
        return {
            "mean_ttft_ms": statistics.mean(s),
            "p95_ttft_ms": s[int(0.95 * len(s))],
            "hit_rate_pct": (ct * 100.0) / max(1, pt),
            "cached_tokens": ct,
            "prompt_tokens": pt,
        }

    all_ttfts = phase_ttfts[1] + phase_ttfts[2] + phase_ttfts[3]
    res = {
        "mode": mode,
        "total_prefill_s": total_s,
        "overall": _stats(all_ttfts, sum(phase_prompt_toks.values()), sum(phase_cached_toks.values())),
        "phase1": _stats(phase_ttfts[1], phase_prompt_toks[1], phase_cached_toks[1]),
        "phase2": _stats(phase_ttfts[2], phase_prompt_toks[2], phase_cached_toks[2]),
        "phase3": _stats(phase_ttfts[3], phase_prompt_toks[3], phase_cached_toks[3]),
    }
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"RESULT_JSON:{mode}:{json.dumps(res)}", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--num-gpu-blocks", type=int, default=160)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.45)
    parser.add_argument("--max-model-len", type=int, default=None)
    args = parser.parse_args()
    run_arm(
        args.arm,
        Path(args.out_json),
        model=args.model,
        num_gpu_blocks=args.num_gpu_blocks,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
