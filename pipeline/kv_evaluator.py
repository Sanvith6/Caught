"""Evaluator for Caught-KV policies on Mooncake .kvbin traces."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN_TRACES = (
    ROOT / "target/public/mooncake/toolagent_trace_train.kvbin",
    ROOT / "target/public/mooncake/conversation_trace_train.kvbin",
)
PERCENTS = (5, 10, 20)


def _exe(name: str) -> Path:
    suffix = ".exe" if (ROOT / "target/release" / f"{name}.exe").exists() else ""
    return ROOT / "target/release" / f"{name}{suffix}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_kv(program_path: str, traces: tuple[Path, ...] = TRAIN_TRACES) -> dict:
    """Compile and evaluate a KV policy across traces and capacities."""
    source = Path(program_path)
    builder, verifier = _exe("policy-build"), _exe("verifier")
    cache = ROOT / "target/kv-eval-cache"
    cache.mkdir(parents=True, exist_ok=True)
    lib_path = cache / f"{_sha256(source)}.dll"
    if not lib_path.exists():
        res = subprocess.run(
            [str(builder), "--source", str(source.resolve()), "--out", str(lib_path)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if res.returncode != 0:
            return {
                "combined_score": -999.0,
                "max_regression": 999.0,
                "eligible": False,
                "error": res.stderr.strip() or res.stdout.strip(),
            }

    gains: list[float] = []
    max_regression = 0.0
    cells_out: list[dict] = []

    for trace in traces:
        b_cache = cache / f"base_{_sha256(trace)}.json"
        if b_cache.exists():
            base = json.loads(b_cache.read_text(encoding="utf-8"))
        else:
            b_res = subprocess.run(
                [str(verifier), "kv-baseline", str(trace)],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            b_cache.write_text(b_res.stdout, encoding="utf-8")
            base = json.loads(b_res.stdout)

        c_res = subprocess.run(
            [str(verifier), "kv-eval", str(lib_path), str(trace)],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        cand = json.loads(c_res.stdout)

        base_map = {(c["policy"], c["percent"]): c for c in base["cells"]}
        for c in cand["cells"]:
            if c["hot_path_allocations"] != 0:
                return {
                    "combined_score": -999.0,
                    "max_regression": 999.0,
                    "eligible": False,
                    "error": "hot_path_allocations > 0",
                }
            pct = c["percent"]
            lru_saved = base_map["vllm_lru", pct]["prefill_cost_saved_pct"]
            s3_saved = base_map["s3fifo", pct]["prefill_cost_saved_pct"]
            oracle_saved = base_map["oracle_min", pct]["prefill_cost_saved_pct"]
            stronger = max(lru_saved, s3_saved)
            gain = (c["prefill_cost_saved_pct"] - stronger) / stronger if stronger > 0 else 0.0
            gains.append(gain)
            if gain < 0:
                max_regression = max(max_regression, -gain)
            cells_out.append({
                "trace": trace.stem,
                "percent": pct,
                "cand": c["prefill_cost_saved_pct"],
                "vllm_lru": lru_saved,
                "s3fifo": s3_saved,
                "oracle_min": oracle_saved,
                "gain": gain,
            })

    mean_gain = sum(gains) / len(gains)
    eligible = max_regression <= 0.02
    return {
        "combined_score": mean_gain if eligible else (-1.0 - max_regression),
        "mean_gain": mean_gain,
        "max_regression": max_regression,
        "eligible": eligible,
        "cells": cells_out,
    }
