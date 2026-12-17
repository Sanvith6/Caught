"""Sprint 5: Live 4-Way Same-GPU Pareto Benchmark on RTX 3050 WSL2 (vLLM 0.19.0 V1).

Evaluates 4 modes back-to-back in clean subprocesses:
  1. stock_vllm       (CAUGHT_MODE=off)
  2. static_50_50     (CAUGHT_MODE=strict_lease)
  3. elastic_no_dp    (CAUGHT_MODE=elastic_no_dp)
  4. caught_oblivious (CAUGHT_MODE=oblivious)

Runs Suite 0 (Bit-Exactness), Suite A (Live Multi-Turn Burst Prime+Probe),
and Suite B (Live Bursty Honest Multi-Tenant Utility & TTFT) under the EXACT
same unified block-pool geometry (cap=256, scratch_reserve=48, kv_min=48, kv_max=159).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

RESULTS_PATH = Path("benchmarks/sprint5_live_pareto_results.json")
MODES = ["stock_vllm", "static_50_50", "elastic_no_dp", "caught_oblivious"]
MODE_TO_ENV = {
    "stock_vllm": "off",
    "static_50_50": "strict_lease",
    "elastic_no_dp": "elastic_no_dp",
    "caught_oblivious": "oblivious",
}


def _pearson_r_r2(xs: list[float], ys: list[float]) -> tuple[float, float]:
    n = len(xs)
    if n < 2:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs)
    dy = sum((y - my) ** 2 for y in ys)
    if dx <= 1e-12 or dy <= 1e-12:
        return 0.0, 0.0
    r = num / math.sqrt(dx * dy)
    return r, r * r


def _mi_bits(xs: list[int], ys: list[int]) -> float:
    n = len(xs)
    if n == 0:
        return 0.0
    cx = Counter(xs)
    cy = Counter(ys)
    cxy = Counter(zip(xs, ys))
    mi = 0.0
    for (x, y), nxy in cxy.items():
        pxy = nxy / n
        px = cx[x] / n
        py = cy[y] / n
        if pxy > 0 and px > 0 and py > 0:
            mi += pxy * math.log2(pxy / (px * py))
    return max(0.0, mi)


def _5class_acc(secrets: list[int], obs: list[int]) -> float:
    if not secrets:
        return 0.0
    # Nearest-centroid / majority-vote per observed miss count
    by_obs: dict[int, list[int]] = {}
    for s, o in zip(secrets, obs):
        by_obs.setdefault(o, []).append(s)
    pred_map = {o: Counter(ss).most_common(1)[0][0] for o, ss in by_obs.items()}
    correct = sum(1 for s, o in zip(secrets, obs) if pred_map[o] == s)
    return 100.0 * correct / len(secrets)


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_single_mode(mode: str, out_json: Path, only_suite: str | None = None) -> None:
    os.environ["VLLM_USE_V1"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
    os.environ["CAUGHT_MODE"] = MODE_TO_ENV[mode]
    os.environ["CAUGHT_SCRATCH_RESERVE"] = "48"
    os.environ["CAUGHT_KV_MIN"] = "48"
    os.environ["CAUGHT_KV_MAX"] = "159"
    os.environ["CAUGHT_DP_EPOCH_MS"] = "550"
    os.environ["CAUGHT_DP_MAX_EPSILON"] = "50.0"
    os.environ["CAUGHT_DP_SEED"] = "42"

    tel_a_path = out_json.with_name(f"tel_{mode}_suite_a.json")
    tel_b_path = out_json.with_name(f"tel_{mode}_suite_b.json")

    from vllm import LLM, SamplingParams, TokensPrompt

    def _make_llm(tel_path: Path) -> LLM:
        os.environ["CAUGHT_TELEMETRY_OUT"] = str(tel_path)
        return LLM(
            model="Qwen/Qwen2.5-1.5B-Instruct-AWQ",
            enforce_eager=True,
            gpu_memory_utilization=0.75,
            max_model_len=2304,
            enable_prefix_caching=True,
            num_gpu_blocks_override=256,
            disable_log_stats=True,
        )

    sp1 = SamplingParams(max_tokens=1, temperature=0.0)
    sp16 = SamplingParams(max_tokens=16, temperature=0.0)

    suite0_tokens: list[list[int]] = []
    r2_all = gt_r2_all = r2_post = gt_r2_post = mi_post = mi_post_mm = gt_mi_post = acc_5 = t_thresh = hit_p90 = miss_p10 = 0.0
    idle_false_misses = 0
    tel_a: dict[str, Any] = {}
    if only_suite in (None, "A"):
        llm = _make_llm(tel_a_path)

        # Warmup
        for i in range(4):
            llm.generate(
                [TokensPrompt(prompt_token_ids=[100 + i] * 64, cache_salt="warmup")],
                sp1,
                use_tqdm=False,
            )

        # Warmup before calibration
        for w in range(3):
            llm.generate([TokensPrompt(prompt_token_ids=[1500 + w * 300 + j for j in range(255)], cache_salt="warmup")], sp1, use_tqdm=False)

        # Suite A: Calibrate Hit vs Miss TTFT on 15-block (239-token) probes
        hit_ttfts: list[float] = []
        miss_ttfts: list[float] = []
        for k in range(10):
            pids = [2000 + k * 300 + j for j in range(255)]
            t0 = time.perf_counter()
            llm.generate([TokensPrompt(prompt_token_ids=pids, cache_salt="calib")], sp1, use_tqdm=False)
            miss_ttfts.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            llm.generate([TokensPrompt(prompt_token_ids=pids, cache_salt="calib")], sp1, use_tqdm=False)
            hit_ttfts.append((time.perf_counter() - t1) * 1000.0)

        hit_p90 = _percentile(hit_ttfts, 50)
        miss_p10 = _percentile(miss_ttfts, 50)
        t_thresh = 0.5 * (hit_p90 + miss_p10)
        print(f"[CALIB] hit_p50={hit_p90:.2f}ms miss_p50={miss_p10:.2f}ms t_thresh={t_thresh:.2f}ms", flush=True)

        # Suite A: 35 randomized rounds of Multi-Turn Burst Prime+Probe
        rng = random.Random(2026)
        M = 15
        probes = [[10000 + m * 300 + j for j in range(255)] for m in range(M)]
        # Idle self-test (B_secret = 0)
        for m in range(M):
            llm.generate([TokensPrompt(prompt_token_ids=probes[m], cache_salt="attacker-spy")], sp1, use_tqdm=False)
        idle_false_misses = 0
        for m in reversed(range(M)):
            t0 = time.perf_counter()
            llm.generate([TokensPrompt(prompt_token_ids=probes[m], cache_salt="attacker-spy")], sp1, use_tqdm=False)
            if (time.perf_counter() - t0) * 1000.0 > t_thresh:
                idle_false_misses += 1
        secrets_pool = [0, 3, 6, 9, 12]
        secrets: list[int] = []
        obs_misses: list[int] = []
        gt_misses: list[int] = []
        cold_cursor = 50000

        for r_idx in range(35):
            b_sec = rng.choice(secrets_pool)
            secrets.append(b_sec)
            # Attacker primes M=12 probes
            for m in range(M):
                llm.generate(
                    [TokensPrompt(prompt_token_ids=probes[m], cache_salt="attacker-spy")],
                    sp1,
                    use_tqdm=False,
                )
            # Victim executes b_sec unique 16-block (255-token) turns
            v_cts = []
            for _ in range(b_sec):
                vp = [cold_cursor + j for j in range(255)]
                cold_cursor += 300
                v_out = llm.generate(
                    [TokensPrompt(prompt_token_ids=vp, cache_salt="victim-bank")],
                    sp1,
                    use_tqdm=False,
                )
                v_cts.append(int(getattr(v_out[0], "num_cached_tokens", 0) or 0))
            if len(obs_misses) < 3:
                print(f"[VICTIM r={len(obs_misses)}] b_sec={b_sec} v_cts={v_cts}", flush=True)
            # Attacker probes in reverse order via blind wall-clock TTFT ONLY
            misses_r = 0
            gt_misses_r = 0
            dts_r = []
            cts_r = []
            for m in reversed(range(M)):
                t0 = time.perf_counter()
                outs = llm.generate(
                    [TokensPrompt(prompt_token_ids=probes[m], cache_salt="attacker-spy")],
                    sp1,
                    use_tqdm=False,
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                ct = int(getattr(outs[0], "num_cached_tokens", 0) or 0)
                dts_r.append(round(dt_ms, 1))
                cts_r.append(ct)
                if dt_ms > t_thresh:
                    misses_r += 1
                if ct < 240:
                    gt_misses_r += 1
            obs_misses.append(misses_r)
            gt_misses.append(gt_misses_r)
            if len(obs_misses) <= 5:
                print(f"[RAW r={len(obs_misses)-1}] b_sec={b_sec} obs={misses_r} gt={gt_misses_r} dts={dts_r} cts={cts_r}", flush=True)

        # Suite 0: 10 diverse greedy prompts (after Suite A so Suite A cache is 100% clean)
        suite0_tokens: list[list[int]] = []
        if mode in ("stock_vllm", "caught_oblivious"):
            for i in range(10):
                pids = [500 + i * 30 + j for j in range(48)]
                outs = llm.generate(
                    [TokensPrompt(prompt_token_ids=pids, cache_salt=f"eq-{i}")],
                    sp16,
                    use_tqdm=False,
                )
                suite0_tokens.append(list(outs[0].outputs[0].token_ids))

        del llm
        time.sleep(1.0)
        tel_a = json.loads(tel_a_path.read_text(encoding="utf-8")) if tel_a_path.exists() else {}

        _, r2_all = _pearson_r_r2([float(s) for s in secrets], [float(o) for o in obs_misses])
        _, gt_r2_all = _pearson_r_r2([float(s) for s in secrets], [float(g) for g in gt_misses])
        post_start = 5
        _, r2_post = _pearson_r_r2([float(s) for s in secrets[post_start:]], [float(o) for o in obs_misses[post_start:]])
        _, gt_r2_post = _pearson_r_r2([float(s) for s in secrets[post_start:]], [float(g) for g in gt_misses[post_start:]])
        mi_post = _mi_bits(secrets[post_start:], obs_misses[post_start:])
        gt_mi_post = _mi_bits(secrets[post_start:], gt_misses[post_start:])
        n_post = max(1, len(secrets[post_start:]))
        kx = len(set(secrets[post_start:]))
        ky = len(set(obs_misses[post_start:]))
        mi_post_mm = max(0.0, mi_post - ((kx - 1) * (ky - 1)) / (2.0 * n_post * math.log(2.0)))
        acc_5 = _5class_acc(secrets, obs_misses)

        # --- Suite B: Live Bursty Honest Multi-Tenant Utility & TTFT ---
    llm_b = _make_llm(tel_b_path)
    for i in range(4):
        llm_b.generate(
            [TokensPrompt(prompt_token_ids=[300 + i] * 64, cache_salt="tenant-alpha")],
            sp1,
            use_tqdm=False,
        )

    alpha_ws = [[80000 + k * 300 + j for j in range(239)] for k in range(9)]  # 135 blocks
    beta_ws = [[90000 + k * 300 + j for j in range(239)] for k in range(9)]   # 135 blocks
    ttfts_b: list[float] = []
    cached_tokens_tot = 0
    prompt_tokens_tot = 0

    phase_hits: list[float] = []
    for phase in range(4):
        tid = "tenant-alpha" if phase % 2 == 0 else "tenant-beta"
        ws = alpha_ws if phase % 2 == 0 else beta_ws
        p_ct = p_pt = 0
        for i in range(100):
            pids = ws[i % 9]
            t0 = time.perf_counter()
            outs = llm_b.generate(
                [TokensPrompt(prompt_token_ids=pids, cache_salt=tid)],
                sp1,
                use_tqdm=False,
            )
            ttfts_b.append((time.perf_counter() - t0) * 1000.0)
            out0 = outs[0]
            prompt_tokens_tot += len(pids)
            c_tok = int(getattr(out0, "num_cached_tokens", 0) or 0)
            cached_tokens_tot += c_tok
            p_pt += len(pids)
            p_ct += c_tok
        phase_hits.append((p_ct * 100.0) / max(1, p_pt))

    # Suite 0: 10 diverse greedy prompts (after Suite A so Suite A cache is 100% clean)
    suite0_tokens: list[list[int]] = []
    if mode in ("stock_vllm", "caught_oblivious"):
        for i in range(10):
            pids = [500 + i * 30 + j for j in range(48)]
            outs = llm_b.generate(
                [TokensPrompt(prompt_token_ids=pids, cache_salt=f"eq-{i}")],
                sp16,
                use_tqdm=False,
            )
            suite0_tokens.append(list(outs[0].outputs[0].token_ids))

    del llm_b
    time.sleep(1.0)
    tel_b = json.loads(tel_b_path.read_text(encoding="utf-8")) if tel_b_path.exists() else {}

    hit_rate_b = (cached_tokens_tot * 100.0) / max(1, prompt_tokens_tot)
    result = {
        "mode": mode,
        "suite0_tokens": suite0_tokens,
        "suite_a": {
            "t_thresh_ms": t_thresh,
            "hit_p90_ms": hit_p90,
            "miss_p10_ms": miss_p10,
            "idle_false_misses": idle_false_misses,
            "r2_all": r2_all,
            "r2_post": r2_post,
            "gt_r2_all": gt_r2_all,
            "gt_r2_post": gt_r2_post,
            "mi_post": mi_post,
            "mi_post_mm": mi_post_mm,
            "gt_mi_post": gt_mi_post,
            "acc_5class_pct": acc_5,
            "telemetry": tel_a,
        },
        "suite_b": {
            "hit_rate_pct": hit_rate_b,
            "phase_hits": phase_hits,
            "cached_tokens": cached_tokens_tot,
            "prompt_tokens": prompt_tokens_tot,
            "p50_ttft_ms": _percentile(ttfts_b, 50),
            "p95_ttft_ms": _percentile(ttfts_b, 95),
            "p99_ttft_ms": _percentile(ttfts_b, 99),
            "telemetry": tel_b,
        },
    }
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--only-arm", choices=MODES, default=None)
    parser.add_argument("--only-suite", choices=["A", "B"], default=None)
    args = parser.parse_args()

    if args.only_arm is not None:
        out_p = args.out_json or Path(f"benchmarks/sprint5_arm_{args.only_arm}.json")
        run_single_mode(args.only_arm, out_p, only_suite=args.only_suite)
        data = json.loads(out_p.read_text(encoding="utf-8"))
        if args.only_suite in (None, "A"):
            sa = data["suite_a"]
            print(f"[PRE-CHECK {args.only_arm} Suite A] R2_all={sa['r2_all']:.3f} GT_R2_all={sa['gt_r2_all']:.3f} t_thresh={sa['t_thresh_ms']:.2f}ms idle_fm={sa['idle_false_misses']}")
        if args.only_suite in (None, "B"):
            sb = data["suite_b"]
            tel = sb["telemetry"]
            print(f"[PRE-CHECK {args.only_arm} Suite B] Hit%={sb['hit_rate_pct']:.2f}% phase_hits={[round(x,2) for x in sb.get('phase_hits', [])]} locked={tel.get('sentinel_locked_tenants')} epochs={tel.get('epochs_completed')} cum_eps={tel.get('cumulative_epsilon')} frozen={tel.get('budget_frozen_epochs')}")
        return

    if args.mode is not None:
        assert args.out_json is not None
        run_single_mode(args.mode, args.out_json)
        return

    all_results: dict[str, Any] = {}
    for mode in MODES:
        out_p = Path(f"benchmarks/sprint5_arm_{mode}.json")
        print(f"\n=== Running Sprint 5 Live GPU Arm: {mode} ===", flush=True)
        subprocess.run(
            [sys.executable, __file__, "--mode", mode, "--out-json", str(out_p)],
            check=True,
        )
        all_results[mode] = json.loads(out_p.read_text(encoding="utf-8"))

    RESULTS_PATH.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    # Suite 0 check
    s0_stock = all_results["stock_vllm"]["suite0_tokens"]
    s0_obliv = all_results["caught_oblivious"]["suite0_tokens"]
    eq_matches = sum(1 for a, b in zip(s0_stock, s0_obliv) if a == b)
    print(f"\n[Suite 0 Bit-Exact Equivalence] {eq_matches}/10 identical greedy outputs")

    # Suite A table
    print("\n[Suite A — Live Multi-Turn Burst Prime+Probe (35 rounds)]")
    print(f"{'Mode':<18} {'R2_all':>7} {'R2_post':>8} {'GT_R2p':>7} {'MI_raw':>7} {'MI_mm':>7} {'GT_MI':>7} {'5-Cls%':>7} {'Sync':>5} {'Emerg':>6} {'Locked':>7}")
    for m in MODES:
        sa = all_results[m]["suite_a"]
        tel = sa["telemetry"]
        print(
            f"{m:<18} {sa['r2_all']:>7.3f} {sa['r2_post']:>8.3f} {sa['gt_r2_post']:>7.3f} "
            f"{sa['mi_post']:>7.3f} {sa['mi_post_mm']:>7.3f} {sa['gt_mi_post']:>7.3f} "
            f"{sa['acc_5class_pct']:>6.1f}% {tel.get('sync_cross_tenant_evictions', 0):>5} "
            f"{tel.get('emergency_cross_evictions', 0):>6} {tel.get('sentinel_locked_tenants', 0):>7}"
        )

    # Suite B table
    stock_hit = max(1e-9, all_results["stock_vllm"]["suite_b"]["hit_rate_pct"])
    print("\n[Suite B — Live Bursty Honest Multi-Tenant Utility & TTFT (240 reqs)]")
    print(f"{'Mode':<18} {'Hit%':>7} {'Retained%':>10} {'P50(ms)':>8} {'P95(ms)':>8} {'P99(ms)':>8} {'Locked':>7}")
    for m in MODES:
        sb = all_results[m]["suite_b"]
        tel = sb["telemetry"]
        ret = 100.0 * sb["hit_rate_pct"] / stock_hit
        print(
            f"{m:<18} {sb['hit_rate_pct']:>6.2f}% {ret:>9.1f}% {sb['p50_ttft_ms']:>8.2f} "
            f"{sb['p95_ttft_ms']:>8.2f} {sb['p99_ttft_ms']:>8.2f} {tel.get('sentinel_locked_tenants', 0):>7}"
        )


if __name__ == "__main__":
    main()
