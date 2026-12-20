"""Sprint 5.5 / Sprint 10 Live Multi-Tenant Stress & Prime+Probe Benchmark."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BenchProfile:
    name: str
    model: str
    dtype: str | None
    gpu_memory_utilization: float
    max_model_len: int
    num_blocks: int
    elastic_cap: int
    scratch_reserve: int
    kv_min: int
    kv_max: int
    epoch_ms: int
    max_epsilon: float
    probe_count: int
    probe_tokens: int
    probe_hit_floor: int
    victim_classes: tuple[int, ...]
    honest_tokens: int
    honest_templates: int
    rounds: int


PROFILES: dict[str, BenchProfile] = {
    "rtx3050-4gb": BenchProfile(
        name="rtx3050-4gb",
        model="Qwen/Qwen2.5-1.5B-Instruct-AWQ",
        dtype=None,
        gpu_memory_utilization=0.75,
        max_model_len=2304,
        num_blocks=256,
        elastic_cap=208,
        scratch_reserve=48,
        kv_min=48,
        kv_max=159,
        epoch_ms=550,
        max_epsilon=50.0,
        probe_count=15,
        probe_tokens=255,
        probe_hit_floor=240,
        victim_classes=(0, 3, 6, 9, 12),
        honest_tokens=128,
        honest_templates=4,
        rounds=30,
    ),
    "l4-7b": BenchProfile(
        name="l4-7b",
        model="Qwen/Qwen2.5-7B-Instruct",
        dtype="bfloat16",
        gpu_memory_utilization=0.90,
        max_model_len=4096,
        num_blocks=2048,
        elastic_cap=1664,
        scratch_reserve=384,
        kv_min=192,
        kv_max=1024,
        epoch_ms=20000,
        max_epsilon=60.0,
        probe_count=28,
        probe_tokens=1023,
        probe_hit_floor=960,
        victim_classes=(0, 6, 12, 18, 24),
        honest_tokens=512,
        honest_templates=4,
        rounds=25,
    ),
}


def resolve_profile(
    profile_name: str = "rtx3050-4gb",
    *,
    model: str | None = None,
    num_blocks: int | None = None,
    elastic_cap: int | None = None,
    scratch_reserve: int | None = None,
) -> BenchProfile:
    if profile_name not in PROFILES:
        raise ValueError(f"Unknown profile {profile_name!r}; expected one of {sorted(PROFILES)}")
    base = PROFILES[profile_name]
    nb = num_blocks if num_blocks is not None else base.num_blocks
    sr = scratch_reserve if scratch_reserve is not None else base.scratch_reserve
    ec = elastic_cap if elastic_cap is not None else (nb - sr if num_blocks is not None or scratch_reserve is not None else base.elastic_cap)
    if ec + sr != nb or ec <= 0 or sr < 0:
        raise ValueError(f"Invalid block split: elastic_cap({ec}) + scratch_reserve({sr}) != num_blocks({nb})")
    return BenchProfile(
        name=base.name,
        model=model or base.model,
        dtype=base.dtype,
        gpu_memory_utilization=base.gpu_memory_utilization,
        max_model_len=base.max_model_len,
        num_blocks=nb,
        elastic_cap=ec,
        scratch_reserve=sr,
        kv_min=base.kv_min if nb == base.num_blocks else max(16, ec // 8),
        kv_max=base.kv_max if nb == base.num_blocks else max(32, int(ec * 0.65)),
        epoch_ms=base.epoch_ms,
        max_epsilon=base.max_epsilon,
        probe_count=base.probe_count,
        probe_tokens=base.probe_tokens,
        probe_hit_floor=base.probe_hit_floor,
        victim_classes=base.victim_classes,
        honest_tokens=base.honest_tokens,
        honest_templates=base.honest_templates,
        rounds=base.rounds,
    )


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
    means = {
        c: sum(o for s, o in zip(secrets, obs) if s == c) / max(1, sum(1 for s in secrets if s == c))
        for c in classes
    }
    correct = sum(1 for s, o in zip(secrets, obs) if min(classes, key=lambda c: abs(o - means[c])) == s)
    return 100.0 * correct / len(secrets)


def _run_arm(mode: str, tel_path: str, prof: BenchProfile) -> dict[str, Any]:
    os.environ["CAUGHT_MODE"] = "off" if mode == "stock_vllm" else "oblivious"
    os.environ["VLLM_USE_V1"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
    os.environ["CAUGHT_DP_EPOCH_MS"] = str(prof.epoch_ms)
    os.environ["CAUGHT_DP_MAX_EPSILON"] = str(prof.max_epsilon)
    os.environ["CAUGHT_DP_MIN_LEASE_BLOCKS"] = str(prof.kv_min)
    os.environ["CAUGHT_SCRATCH_RESERVE"] = str(prof.scratch_reserve)
    os.environ["CAUGHT_KV_MAX"] = str(prof.kv_max)
    os.environ["CAUGHT_TELEMETRY_OUT"] = tel_path
    if mode != "stock_vllm" and not os.environ.get("CAUGHT_TELEMETRY_PATH"):
        os.environ["CAUGHT_TELEMETRY_PATH"] = "/tmp/snap_55_live.json"

    from vllm import LLM, SamplingParams, TokensPrompt

    llm_kwargs: dict[str, Any] = {
        "model": prof.model,
        "enforce_eager": True,
        "gpu_memory_utilization": prof.gpu_memory_utilization,
        "max_model_len": prof.max_model_len,
        "enable_prefix_caching": True,
        "num_gpu_blocks_override": prof.num_blocks,
        "disable_log_stats": True,
    }
    if prof.dtype:
        llm_kwargs["dtype"] = prof.dtype
    llm = LLM(**llm_kwargs)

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
    post_4a_snap: dict[str, Any] = {}
    snap_env = os.environ.get("CAUGHT_TELEMETRY_PATH")
    if mode == "caught_oblivious" and snap_env:
        time.sleep(max(0.6, prof.epoch_ms / 1000.0 + 0.1))
        llm.generate(
            [TokensPrompt(prompt_token_ids=[1500 + j for j in range(prof.probe_tokens)], cache_salt="warmup")],
            SamplingParams(max_tokens=1, temperature=0.0),
            use_tqdm=False,
        )
        if Path(snap_env).exists():
            post_4a_snap = json.loads(Path(snap_env).read_text(encoding="utf-8"))

    # --- Test 4B: Loaded 6-Tenant Live GPU Prime+Probe Attack ---
    def _safe_prompt(seq_id: int, length: int) -> list[int]:
        # Strictly within [100, 100_100) (< Qwen2.5 vocab 151,936 / 152,064) with unique block-0 prefix.
        hi = 100 + ((seq_id // 10_000) % 50_000)
        lo = 100 + (seq_id % 10_000)
        return [hi, lo] + [100 + ((j * 7 + seq_id) % 50_000) for j in range(length - 2)]

    use_safe = prof.name != "rtx3050-4gb"
    sp1 = SamplingParams(max_tokens=1, temperature=0.0)
    tok_stride = prof.probe_tokens + 64
    for w in range(3):
        wp = _safe_prompt(1 + w, prof.probe_tokens) if use_safe else [1500 + w * tok_stride + j for j in range(prof.probe_tokens)]
        llm.generate([TokensPrompt(prompt_token_ids=wp, cache_salt="warmup")], sp1, use_tqdm=False)
    hit_ttfts, miss_ttfts = [], []
    for k in range(8):
        pids = _safe_prompt(100 + k, prof.probe_tokens) if use_safe else [2000 + k * tok_stride + j for j in range(prof.probe_tokens)]
        t0 = time.perf_counter()
        llm.generate([TokensPrompt(prompt_token_ids=pids, cache_salt="calib")], sp1, use_tqdm=False)
        miss_ttfts.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        llm.generate([TokensPrompt(prompt_token_ids=pids, cache_salt="calib")], sp1, use_tqdm=False)
        hit_ttfts.append((time.perf_counter() - t1) * 1000.0)
    t_thresh = 0.5 * (sorted(hit_ttfts)[len(hit_ttfts) // 2] + sorted(miss_ttfts)[len(miss_ttfts) // 2])

    M = prof.probe_count
    probes = [
        _safe_prompt(1000 + m, prof.probe_tokens) if use_safe else [10000 + m * tok_stride + j for j in range(prof.probe_tokens)]
        for m in range(M)
    ]
    honest_tenants = [f"honest-{i}" for i in range(4)]
    h_stride = prof.honest_tokens + 64
    honest_base = 10000 + (M + 4) * tok_stride
    honest_prefixes = {
        h: [
            _safe_prompt(10_000 + idx * 100 + t, prof.honest_tokens)
            if use_safe
            else [honest_base + idx * prof.honest_templates * h_stride + t * h_stride + j for j in range(prof.honest_tokens)]
            for t in range(prof.honest_templates)
        ]
        for idx, h in enumerate(honest_tenants)
    }

    rng = random.Random(2026)
    secrets, obs, gt_obs = [], [], []
    cold_cursor = honest_base + 8 * prof.honest_templates * h_stride + 5000
    victim_seq = 100_000
    honest_hits = 0
    honest_total = 0

    for _r_idx in range(prof.rounds):
        for h in honest_tenants:
            hp = rng.choice(honest_prefixes[h])
            ho = llm.generate([TokensPrompt(prompt_token_ids=hp, cache_salt=h)], sp1, use_tqdm=False)
            ct = int(getattr(ho[0], "num_cached_tokens", 0) or 0)
            honest_hits += ct
            honest_total += len(hp) - 1

        b_sec = rng.choice(prof.victim_classes)
        secrets.append(b_sec)
        for m in range(M):
            llm.generate([TokensPrompt(prompt_token_ids=probes[m], cache_salt="attacker-spy")], sp1, use_tqdm=False)
        for _ in range(b_sec):
            if use_safe:
                vp = _safe_prompt(victim_seq, prof.probe_tokens)
                victim_seq += 1
            else:
                vp = [cold_cursor + j for j in range(prof.probe_tokens)]
                cold_cursor += tok_stride
            llm.generate([TokensPrompt(prompt_token_ids=vp, cache_salt="victim-bank")], sp1, use_tqdm=False)
        misses_r, gt_r = 0, 0
        for m in reversed(range(M)):
            t0 = time.perf_counter()
            outs = llm.generate([TokensPrompt(prompt_token_ids=probes[m], cache_salt="attacker-spy")], sp1, use_tqdm=False)
            if (time.perf_counter() - t0) * 1000.0 > t_thresh:
                misses_r += 1
            if int(getattr(outs[0], "num_cached_tokens", 0) or 0) < prof.probe_hit_floor:
                gt_r += 1
        obs.append(misses_r)
        gt_obs.append(gt_r)

    import gc

    del llm
    gc.collect()
    time.sleep(2.5)
    tel: dict[str, Any] = {}
    for wait_i in range(5):
        if Path(tel_path).exists():
            tel = json.loads(Path(tel_path).read_text(encoding="utf-8"))
            break
        time.sleep(1.0)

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
        "profile": {
            "name": prof.name,
            "model": prof.model,
            "num_blocks": prof.num_blocks,
            "elastic_cap": prof.elastic_cap,
            "scratch_reserve": prof.scratch_reserve,
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Live multi-tenant KV-cache stress & Prime+Probe benchmark")
    p.add_argument("--profile", choices=tuple(PROFILES.keys()), default="rtx3050-4gb")
    p.add_argument("--model", default=None)
    p.add_argument("--num-blocks", type=int, default=None)
    p.add_argument("--elastic-cap", type=int, default=None)
    p.add_argument("--scratch-reserve", type=int, default=None)
    p.add_argument("--worker", choices=("stock_vllm", "caught_oblivious"), default=None)
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    prof = resolve_profile(
        args.profile,
        model=args.model,
        num_blocks=args.num_blocks,
        elastic_cap=args.elastic_cap,
        scratch_reserve=args.scratch_reserve,
    )
    if args.worker:
        tel_path = f"/tmp/tel_55_{args.worker}.json"
        res = _run_arm(args.worker, tel_path, prof)
        Path(f"/tmp/res_55_{args.worker}.json").write_text(json.dumps(res), encoding="utf-8")
        return

    extra: list[str] = ["--profile", prof.name]
    if args.model:
        extra += ["--model", args.model]
    if args.num_blocks is not None:
        extra += ["--num-blocks", str(args.num_blocks)]
    if args.elastic_cap is not None:
        extra += ["--elastic-cap", str(args.elastic_cap)]
    if args.scratch_reserve is not None:
        extra += ["--scratch-reserve", str(args.scratch_reserve)]

    results: dict[str, Any] = {}
    for mode in ("stock_vllm", "caught_oblivious"):
        print(f"\n=== Running Live Stress Arm: {mode} (profile={prof.name}, blocks={prof.num_blocks}) ===", flush=True)
        subprocess.run([sys.executable, __file__, *extra, "--worker", mode], check=True)
        results[mode] = json.loads(Path(f"/tmp/res_55_{mode}.json").read_text(encoding="utf-8"))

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


if __name__ == "__main__":
    main()
