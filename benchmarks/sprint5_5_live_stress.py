"""Sprint 5.5 Live RTX 3050 Concurrent Continuous-Batching Stress & Loaded 6-Tenant Attack."""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _pearson_r2(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    if den <= 1e-12:
        return 0.0
    r = num / den
    return r * r


def _mi_bits(xs: list[int], ys: list[int]) -> float:
    n = len(xs)
    if n == 0:
        return 0.0
    px: dict[int, int] = {}
    py: dict[int, int] = {}
    pxy: dict[tuple[int, int], int] = {}
    for x, y in zip(xs, ys):
        px[x] = px.get(x, 0) + 1
        py[y] = py.get(y, 0) + 1
        pxy[(x, y)] = pxy.get((x, y), 0) + 1
    mi = 0.0
    for (x, y), cxy in pxy.items():
        mi += (cxy / n) * math.log2((cxy * n) / (px[x] * py[y]))
    return max(0.0, mi)


def _5cls_acc(secrets: list[int], obs: list[int]) -> float:
    if not secrets:
        return 0.0
    classes = sorted(set(secrets))
    means = {c: sum(o for s, o in zip(secrets, obs) if s == c) / max(1, sum(1 for s in secrets if s == c)) for c in classes}
    correct = sum(1 for s, o in zip(secrets, obs) if min(classes, key=lambda c: abs(o - means[c])) == s)
    return 100.0 * correct / len(secrets)


def _run_arm(mode: str, tel_path: str) -> dict:
    os.environ["CAUGHT_MODE"] = "off" if mode == "stock_vllm" else "oblivious"
    os.environ["VLLM_USE_V1"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
    os.environ["CAUGHT_DP_EPOCH_MS"] = "550"
    os.environ["CAUGHT_DP_MAX_EPSILON"] = "50.0"
    os.environ["CAUGHT_TELEMETRY_OUT"] = tel_path
    if mode != "stock_vllm" and not os.environ.get("CAUGHT_TELEMETRY_PATH"):
        os.environ["CAUGHT_TELEMETRY_PATH"] = "/tmp/snap_55_live.json"

    from vllm import LLM, SamplingParams, TokensPrompt

    llm = LLM(
        model="Qwen/Qwen2.5-1.5B-Instruct-AWQ",
        enforce_eager=True,
        gpu_memory_utilization=0.75,
        max_model_len=2304,
        enable_prefix_caching=True,
        num_gpu_blocks_override=256,
        disable_log_stats=True,
    )

    # --- Test 4A: Concurrent Continuous-Batching Multi-Tenant Stress (32 reqs, 8 tenants) ---
    rng4a = random.Random(404)
    batch_prompts = []
    batch_sps = []
    for i in range(32):
        tid = f"batch-tenant-{i % 8}"
        plen = rng4a.choice([64, 128, 192, 256, 384])
        dlen = rng4a.choice([16, 32, 48, 64])
        pids = [1000 + (i % 8) * 500 + (j if j < 32 else i * 400 + j) for j in range(plen)]
        batch_prompts.append(TokensPrompt(prompt_token_ids=pids, cache_salt=tid))
        batch_sps.append(SamplingParams(max_tokens=dlen, temperature=0.0))

    outs4a = llm.generate(batch_prompts, batch_sps, use_tqdm=False)
    outputs_4a = [list(o.outputs[0].token_ids) for o in outs4a]
    post_4a_snap = {}
    snap_env = os.environ.get("CAUGHT_TELEMETRY_PATH")
    if mode == "caught_oblivious" and snap_env:
        time.sleep(0.6)
        llm.generate([TokensPrompt(prompt_token_ids=[1500 + j for j in range(255)], cache_salt="warmup")], SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)
        if Path(snap_env).exists():
            post_4a_snap = json.loads(Path(snap_env).read_text())

    # --- Test 4B: Loaded 6-Tenant Live GPU Prime+Probe Attack ---
    sp1 = SamplingParams(max_tokens=1, temperature=0.0)
    # Warmup & calibrate
    for w in range(3):
        llm.generate([TokensPrompt(prompt_token_ids=[1500 + w * 300 + j for j in range(255)], cache_salt="warmup")], sp1, use_tqdm=False)
    hit_ttfts, miss_ttfts = [], []
    for k in range(8):
        pids = [2000 + k * 300 + j for j in range(255)]
        t0 = time.perf_counter()
        llm.generate([TokensPrompt(prompt_token_ids=pids, cache_salt="calib")], sp1, use_tqdm=False)
        miss_ttfts.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        llm.generate([TokensPrompt(prompt_token_ids=pids, cache_salt="calib")], sp1, use_tqdm=False)
        hit_ttfts.append((time.perf_counter() - t1) * 1000.0)
    t_thresh = 0.5 * (sorted(hit_ttfts)[len(hit_ttfts) // 2] + sorted(miss_ttfts)[len(miss_ttfts) // 2])

    M = 15
    probes = [[10000 + m * 300 + j for j in range(255)] for m in range(M)]
    honest_tenants = [f"honest-{i}" for i in range(4)]
    honest_prefixes = {
        h: [[30000 + idx * 2000 + t * 300 + j for j in range(128)] for t in range(4)]
        for idx, h in enumerate(honest_tenants)
    }

    rng = random.Random(2026)
    secrets, obs, gt_obs = [], [], []
    cold_cursor = 50000
    honest_hits = 0
    honest_total = 0

    for r_idx in range(30):
        # 4 honest background tenants each send 1 request
        for h in honest_tenants:
            hp = rng.choice(honest_prefixes[h])
            ho = llm.generate([TokensPrompt(prompt_token_ids=hp, cache_salt=h)], sp1, use_tqdm=False)
            ct = int(getattr(ho[0], "num_cached_tokens", 0) or 0)
            honest_hits += ct
            honest_total += len(hp) - 1

        b_sec = rng.choice([0, 3, 6, 9, 12])
        secrets.append(b_sec)
        for m in range(M):
            llm.generate([TokensPrompt(prompt_token_ids=probes[m], cache_salt="attacker-spy")], sp1, use_tqdm=False)
        for _ in range(b_sec):
            vp = [cold_cursor + j for j in range(255)]
            cold_cursor += 300
            llm.generate([TokensPrompt(prompt_token_ids=vp, cache_salt="victim-bank")], sp1, use_tqdm=False)
        misses_r, gt_r = 0, 0
        for m in reversed(range(M)):
            t0 = time.perf_counter()
            outs = llm.generate([TokensPrompt(prompt_token_ids=probes[m], cache_salt="attacker-spy")], sp1, use_tqdm=False)
            if (time.perf_counter() - t0) * 1000.0 > t_thresh:
                misses_r += 1
            if int(getattr(outs[0], "num_cached_tokens", 0) or 0) < 240:
                gt_r += 1
        obs.append(misses_r)
        gt_obs.append(gt_r)

    del llm
    tel = {}
    if Path(tel_path).exists():
        tel = json.loads(Path(tel_path).read_text())

    return {
        "outputs_4a": outputs_4a,
        "r2_all": _pearson_r2(secrets, obs),
        "r2_post": _pearson_r2(secrets[4:], obs[4:]),
        "gt_r2_all": _pearson_r2(secrets, gt_obs),
        "gt_r2_post": _pearson_r2(secrets[4:], gt_obs[4:]),
        "mi_mm": _mi_bits(secrets[4:], obs[4:]),
        "cls5_pct": _5cls_acc(secrets, obs),
        "honest_hit_pct": 100.0 * honest_hits / max(1, honest_total),
        "post_4a_snap": post_4a_snap,
        "tel": tel,
    }


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        mode = sys.argv[2]
        tel_path = f"/tmp/tel_55_{mode}.json"
        res = _run_arm(mode, tel_path)
        Path(f"/tmp/res_55_{mode}.json").write_text(json.dumps(res))
        return

    results = {}
    for mode in ("stock_vllm", "caught_oblivious"):
        print(f"\n=== Running Sprint 5.5 Live Stress Arm: {mode} ===", flush=True)
        subprocess.run([sys.executable, __file__, "--worker", mode], check=True)
        results[mode] = json.loads(Path(f"/tmp/res_55_{mode}.json").read_text())

    exact_4a = sum(
        1 for a, b in zip(results["stock_vllm"]["outputs_4a"], results["caught_oblivious"]["outputs_4a"]) if a == b
    )
    print(f"\n[Live Test 4A Continuous Batching] Bit-Exact={exact_4a}/32")
    for mode in ("stock_vllm", "caught_oblivious"):
        r = results[mode]
        tel = r.get("tel", {})
        print(
            f"[Live Test 4B 6-Tenant {mode:16s}] R2_all={r['r2_all']:.3f} R2_post={r['r2_post']:.3f} "
            f"GT_R2_all={r['gt_r2_all']:.3f} GT_R2_post={r['gt_r2_post']:.3f} MI_mm={r['mi_mm']:.3f} "
            f"5-Cls%={r['cls5_pct']:.1f}% honest_hit%={r['honest_hit_pct']:.2f}% "
            f"locked={tel['sentinel_locked_tenants'] if tel else 0} "
            f"sync={tel['sync_cross_tenant_evictions'] if tel else 0} "
            f"emerg={tel['emergency_cross_evictions'] if tel else 0}"
        )
        if mode == "caught_oblivious":
            print("  sentinel_tenants:", tel.get("sentinel_tenants", {}), flush=True)
            print("  tenant_leases:", tel.get("tenant_leases", {}), flush=True)
            print("  idle_conservation:", {k: tel.get(k) for k in ("total_active_blocks", "virgin_blocks", "total_cached_free_blocks", "sum_leases")}, flush=True)


if __name__ == "__main__":
    main()
