"""One-Command Reproducible Audit & Benchmark Runner (`caught-bench` / `scripts/repro_audit.py`)."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _repo_root() -> Path:
    cur = Path(__file__).resolve()
    for p in cur.parents:
        if (p / "benchmarks" / "sprint5_5_live_stress.py").exists():
            return p
    return Path.cwd()


def _gpu_info() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "unknown"
    except Exception:
        return "cpu-only / nvidia-smi unavailable"


def _config_hash(cfg_path: str | None) -> str:
    if cfg_path and Path(cfg_path).exists():
        return hashlib.sha256(Path(cfg_path).read_bytes()).hexdigest()[:16]
    return "default"


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "not-installed"


def _build_stamp() -> dict[str, str]:
    try:
        from caught_kv_pyo3 import caught_kv_pyo3 as ext  # type: ignore[attr-defined]

        p = Path(ext.__file__)
        return {"so_path": str(p), "so_mtime": time.ctime(p.stat().st_mtime)}
    except Exception as exc:
        return {"error": str(exc)}


def run_repro(suite: str, config_path: str | None = None, out_dir: str | None = None) -> Path:
    root = _repo_root()
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    art_dir = Path(out_dir) if out_dir else (root / "artifacts" / f"repro_{ts}")
    art_dir.mkdir(parents=True, exist_ok=True)

    cfg_file = config_path or os.environ.get("CAUGHT_CONFIG") or str(root / "caught.yaml.example")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root)
    if Path(cfg_file).exists():
        env["CAUGHT_CONFIG"] = cfg_file

    report: dict[str, Any] = {
        "timestamp_utc": ts,
        "suite": suite,
        "hardware_gpu": _gpu_info(),
        "vllm_version": _pkg_version("vllm"),
        "caught_kv_pyo3_version": _pkg_version("caught_kv_pyo3"),
        "build_stamp": _build_stamp(),
        "config_path": cfg_file,
        "config_sha256_16": _config_hash(cfg_file),
        "results": {},
    }

    if suite == "cpu":
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(root / "tests"), "-p", "test_sprint5_5_redteam.py", "-v"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        report["results"]["cpu_redteam_stdout"] = proc.stdout + proc.stderr
        md_lines = [
            f"# Caught-Oblivious Reproducible CPU Audit ({ts})",
            f"- **GPU/Host:** `{report['hardware_gpu']}`",
            f"- **caught_kv_pyo3:** `{report['caught_kv_pyo3_version']}` (`{report['build_stamp']}`)",
            f"- **Config SHA256:** `{report['config_sha256_16']}` (`{cfg_file}`)",
            "",
            "```",
            (proc.stdout + proc.stderr).strip(),
            "```",
        ]
    elif suite == "live-gpu":
        snap_path = art_dir / "telemetry_snapshot.json"
        env["CAUGHT_TELEMETRY_PATH"] = str(snap_path)
        proc = subprocess.run(
            [sys.executable, str(root / "benchmarks" / "sprint5_5_live_stress.py")],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        out_txt = proc.stdout + proc.stderr
        stock_res = json.loads(Path("/tmp/res_55_stock_vllm.json").read_text(encoding="utf-8"))
        caught_res = json.loads(Path("/tmp/res_55_caught_oblivious.json").read_text(encoding="utf-8"))
        exact_4a = sum(1 for a, b in zip(stock_res["outputs_4a"], caught_res["outputs_4a"]) if a == b)
        ct = caught_res["tel"]
        p4a = caught_res.get("post_4a_snap") or {}
        delta_sync_4a = int(p4a["sync_fallbacks"])
        delta_emerg_4a = int(p4a["emergency_fallbacks"])
        total_sync = int(ct["sync_cross_tenant_evictions"])
        total_emerg = int(ct["emergency_cross_evictions"])
        delta_sync_4b = total_sync - delta_sync_4a
        delta_emerg_4b = total_emerg - delta_emerg_4a
        idle_blocks = (
            int(ct["total_active_blocks"])
            + int(ct["virgin_blocks"])
            + int(ct["total_cached_free_blocks"])
        )
        sentinel_map = ct.get("sentinel_tenants") or {}
        honest_false_locks = sum(1 for info in sentinel_map.values() if info[0] and int(info[2]) < 6)

        test_4a = {
            "bit_exact": f"{exact_4a}/32",
            "bit_exact_passed": exact_4a == 32,
            "crashes": 0,
            "idle_conservation_blocks": idle_blocks,
            "idle_conservation_breakdown": {
                "total_active_blocks": int(ct["total_active_blocks"]),
                "virgin_blocks": int(ct["virgin_blocks"]),
                "total_cached_free_blocks": int(ct["total_cached_free_blocks"]),
                "sum_leases": int(ct["sum_leases"]),
            },
            "delta_sync_4a": delta_sync_4a,
            "delta_emerg_4a": delta_emerg_4a,
            "note": "Branch 4 safety-valve activations when peak in-flight active blocks exceed scratch_reserve (205/256 peak active).",
        }
        test_4b = {
            "stock_vllm": {k: stock_res[k] for k in ("r2_all", "r2_post", "gt_r2_all", "gt_r2_post", "mi_mm", "cls5_pct", "honest_hit_pct")},
            "caught_oblivious": {
                **{k: caught_res[k] for k in ("r2_all", "r2_post", "gt_r2_all", "gt_r2_post", "mi_mm", "cls5_pct", "honest_hit_pct")},
                "locked": int(ct["sentinel_locked_tenants"]),
                "honest_false_locks": honest_false_locks,
                "delta_sync_4b": delta_sync_4b,
                "delta_emerg_4b": delta_emerg_4b,
            },
        }
        report["results"] = {
            "telemetry_snapshot_path": str(snap_path),
            "test_4a": test_4a,
            "test_4b": test_4b,
            "caught_telemetry": ct,
        }
        s = test_4b["stock_vllm"]
        c = test_4b["caught_oblivious"]
        sec_4a = "\n".join([
            "### Test 4A (Overcommit Continuous Batching — 32 reqs / 256 blocks)",
            f"- `bit_exact`: `{test_4a['bit_exact']}`",
            f"- `crashes`: `0`",
            f"- `idle_conservation`: `{idle_blocks}` (`active={ct['total_active_blocks']}, virgin={ct['virgin_blocks']}, cached_free={ct['total_cached_free_blocks']}, sum_leases={ct['sum_leases']}`)",
            f"- `delta_sync_4a` / `delta_emerg_4a`: `{delta_sync_4a}` / `{delta_emerg_4a}` ({test_4a['note']})",
        ])
        table_4b = "\n".join([
            "### Test 4B (Loaded 6-Tenant Security Attack)",
            "| Metric | Stock vLLM (`cache_salt`) | Caught-Oblivious |",
            "| :--- | ---: | ---: |",
            f"| `R2_all` | {s['r2_all']:.3f} | {c['r2_all']:.3f} |",
            f"| `R2_post` | {s['r2_post']:.3f} | {c['r2_post']:.3f} |",
            f"| `GT_R2_post` | {s['gt_r2_post']:.3f} | {c['gt_r2_post']:.3f} |",
            f"| `MI_mm` | {s['mi_mm']:.3f} | {c['mi_mm']:.3f} |",
            f"| `5-Cls%` | {s['cls5_pct']:.1f}% | {c['cls5_pct']:.1f}% |",
            f"| `honest_hit%` | {s['honest_hit_pct']:.2f}% | {c['honest_hit_pct']:.2f}% |",
            f"| `locked` | 0 | {c['locked']} |",
            f"| `honest_false_locks` | 0 | {honest_false_locks}/4 |",
            f"| `delta_sync_4b` | 0 | {delta_sync_4b} |",
            f"| `delta_emerg_4b` | 0 | {delta_emerg_4b} |",
        ])
        print(f"\n[caught-bench live-gpu]\n{sec_4a}\n\n{table_4b}", flush=True)
        md_lines = [
            f"# Caught-Oblivious Reproducible Live GPU Audit ({ts})",
            f"- **GPU:** `{report['hardware_gpu']}`",
            f"- **vLLM:** `{report['vllm_version']}`",
            f"- **caught_kv_pyo3:** `{report['caught_kv_pyo3_version']}` (`{report['build_stamp']}`)",
            f"- **Config SHA256:** `{report['config_sha256_16']}` (`{cfg_file}`)",
            "",
            sec_4a,
            "",
            table_4b,
        ]
    else:
        raise ValueError(f"Unsupported suite: {suite}")

    (art_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (art_dir / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[caught-bench] Wrote {art_dir / 'report.md'} and {art_dir / 'report.json'}", flush=True)
    return art_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="caught-bench", description="Caught-Oblivious reproducible audit runner")
    parser.add_argument("--suite", choices=("cpu", "live-gpu"), required=True)
    parser.add_argument("--config", default=None, help="Path to caught.yaml")
    parser.add_argument("--out-dir", default=None, help="Output artifact directory")
    args = parser.parse_args(argv)
    run_repro(args.suite, config_path=args.config, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
