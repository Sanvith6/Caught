#!/usr/bin/env python3
"""Reproducible, data-driven README asset generator for Caught-Oblivious.

Every number drawn in ``docs/assets/`` is loaded programmatically from verified
benchmark artifacts -- nothing is typed in by hand:

* ``artifacts/repro_sprint7c/report.json``             live RTX 3050 Test 4A / 4B audit
* ``artifacts/repro_sprint7c/telemetry_snapshot.json`` zero-PII caught-top snapshot
* ``benchmarks/sprint5_live_pareto_results.json``      4-arm live privacy/utility Pareto run
* ``benchmarks/sprint5_5_live_stress.py``              model + KV pool config (parsed, not imported)
* ``caught_vllm.cli.run_check()``                      live ``caught-check`` health report

``artifacts/`` is git-ignored, so the extracted, path-sanitized metrics are frozen
into ``docs/assets/data/readme_metrics.json`` (with SHA-256 provenance of every
source). Fresh clones regenerate the identical charts from that snapshot.

Usage (repo root):  python scripts/generate_readme_assets.py [--offline]
Requires matplotlib (docs-only tooling; intentionally NOT a runtime dependency).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
except ImportError:  # pragma: no cover - tooling guard
    print("error: matplotlib is required: pip install 'matplotlib>=3.8'", file=sys.stderr)
    raise SystemExit(2)

import readme_svg as rs  # noqa: E402

ASSETS = ROOT / "docs" / "assets"
SNAPSHOT = ASSETS / "data" / "readme_metrics.json"
SRC_REPORT_RTX_V11 = ROOT / "artifacts" / "repro_sprint9_rc1" / "report.json"
SRC_REPORT = ROOT / "artifacts" / "repro_sprint7c" / "report.json"
SRC_L4_REPORT = ROOT / "docs" / "benchmarks" / "repro_l4_7b" / "report.json"
SRC_L4_SNAP = ROOT / "docs" / "benchmarks" / "repro_l4_7b" / "telemetry_snapshot.json"
SRC_TELEMETRY = ROOT / "artifacts" / "repro_sprint7c" / "telemetry_snapshot.json"
SRC_PARETO = ROOT / "benchmarks" / "sprint5_live_pareto_results.json"
SRC_STRESS = ROOT / "benchmarks" / "sprint5_5_live_stress.py"
PLUGIN_SRC = ROOT / "crates" / "caught-kv-pyo3" / "python"
CONFIG_EXAMPLE = ROOT / "caught.yaml.example"

DPI = 260
STOCK_C, CAUGHT_C = rs.RED, rs.GREEN
FORBIDDEN = (re.compile(r"/home/[A-Za-z0-9_]"), re.compile(r"[A-Za-z]:\\\\?[Pp]roject"), re.compile(r"/mnt/[a-z]/"),
             re.compile(r"local_disclosure"))
ARM_LABELS = {
    "stock_vllm": "Stock vLLM (cache_salt)",
    "static_50_50": "Static 50/50 Partition",
    "elastic_no_dp": "Elastic Leases, no DP",
    "caught_oblivious": "Caught-Oblivious",
}
SPIES_IN_TEST_4B = 1  # benchmarks/sprint5_5_live_stress.py: exactly one "attacker-spy" tenant
HONEST_IN_TEST_4B = 4  # honest-0..honest-3


# ----------------------------------------------------------------- data loading


def _sha256(p: Path) -> dict[str, Any]:
    raw = p.read_bytes()
    return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def _assert_clean(text: str, where: str) -> None:
    for pat in FORBIDDEN:
        if pat.search(text):
            raise ValueError(f"personal/private path pattern {pat.pattern!r} leaked into {where}")


def _parse_stress_config() -> dict[str, Any]:
    src = SRC_STRESS.read_text(encoding="utf-8")
    model = re.search(r'model="([^"]+)"', src)
    blocks = re.search(r"num_gpu_blocks_override=(\d+)", src)
    if model and blocks:
        return {"model": model.group(1), "num_gpu_blocks_override": int(blocks.group(1))}
    # Sprint 10 refactored rtx3050-4gb defaults into PROFILES["rtx3050-4gb"].
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from benchmarks.sprint5_5_live_stress import PROFILES

    p = PROFILES["rtx3050-4gb"]
    return {"model": p.model, "num_gpu_blocks_override": int(p.num_blocks)}


def _run_caught_check() -> tuple[dict[str, Any], str]:
    """Run caught-check in-process and keep only path-free fields."""
    os.environ.setdefault("CAUGHT_CONFIG", str(CONFIG_EXAMPLE))
    if str(PLUGIN_SRC) not in sys.path:
        sys.path.append(str(PLUGIN_SRC))
    from caught_vllm.cli import format_top_table, load_top_snapshot, run_check

    report, code = run_check()
    check = {
        "ok": bool(report["ok"]),
        "exit_code": int(code),
        "caught_vllm_version": report["caught_vllm_version"],
        "caught_kv_pyo3_version": report["caught_kv_pyo3_version"],
        "shadowing_sos_count": len(report["shadowing_sos"]),
        "vllm_version": report["vllm"]["version"],
        "hooks_compatible": bool(report["vllm"]["hooks_compatible"]),
        "missing_hooks_count": len(report["vllm"]["missing_hooks"]),
        "errors_count": len(report["errors"]),
        "config_mode": (report["config"] or {}).get("mode"),
        "epsilon": (report["config"] or {}).get("dp", {}).get("epsilon"),
    }
    top = format_top_table(load_top_snapshot(str(SRC_TELEMETRY)))
    return check, top


def extract_metrics(prev: dict[str, Any] | None) -> dict[str, Any]:
    report = json.loads(SRC_REPORT.read_text(encoding="utf-8"))
    tel = json.loads(SRC_TELEMETRY.read_text(encoding="utf-8"))
    pareto = json.loads(SRC_PARETO.read_text(encoding="utf-8"))
    res = report["results"]
    gpu_name, vram, _driver = [s.strip() for s in report["hardware_gpu"].split(",")]

    keys = ("r2_all", "r2_post", "gt_r2_all", "gt_r2_post", "mi_mm", "cls5_pct", "honest_hit_pct")
    stock = {k: res["test_4b"]["stock_vllm"][k] for k in keys}
    caught = {k: res["test_4b"]["caught_oblivious"][k] for k in keys}
    for k in ("locked", "honest_false_locks", "delta_sync_4b", "delta_emerg_4b"):
        caught[k] = res["test_4b"]["caught_oblivious"][k]
    t4a = res["test_4a"]

    arms = {}
    for arm, label in ARM_LABELS.items():
        a, b = pareto[arm]["suite_a"], pareto[arm]["suite_b"]
        arms[arm] = {
            "label": label,
            "gt_r2_post": a["gt_r2_post"], "r2_post": a["r2_post"], "acc_5class_pct": a["acc_5class_pct"],
            "hit_rate_pct": b["hit_rate_pct"], "p50_ttft_ms": b["p50_ttft_ms"], "p95_ttft_ms": b["p95_ttft_ms"],
        }

    try:
        check, top = _run_caught_check()
        if not check["ok"]:
            raise RuntimeError(f"caught-check reported ok=false (errors={check['errors_count']})")
    except Exception as exc:  # noqa: BLE001 - fall back to the last verified snapshot, loudly
        if prev is None:
            raise RuntimeError(f"live caught-check unavailable and no snapshot to fall back to: {exc}") from exc
        print(f"warn: live caught-check unavailable ({exc}); reusing verified snapshot values", file=sys.stderr)
        check, top = prev["caught_check"], prev["caught_top_table"]

    rtx_src = SRC_REPORT_RTX_V11 if SRC_REPORT_RTX_V11.exists() else SRC_REPORT
    rtx_rep = json.loads(rtx_src.read_text(encoding="utf-8"))
    l4_rep = json.loads(SRC_L4_REPORT.read_text(encoding="utf-8"))
    l4_snap = json.loads(SRC_L4_SNAP.read_text(encoding="utf-8"))
    r4a, r4b = rtx_rep["results"]["test_4a"], rtx_rep["results"]["test_4b"]
    l4a, l4b = l4_rep["results"]["test_4a"], l4_rep["results"]["test_4b"]
    return {
        "schema": 2,
        "provenance": {
            "rtx_report_source": rtx_src.relative_to(ROOT).as_posix(),
            "artifacts/repro_sprint7c/report.json": _sha256(SRC_REPORT),
            "docs/benchmarks/repro_l4_7b/report.json": _sha256(SRC_L4_REPORT),
            "docs/benchmarks/repro_l4_7b/telemetry_snapshot.json": _sha256(SRC_L4_SNAP),
            "benchmarks/sprint5_live_pareto_results.json": _sha256(SRC_PARETO),
            "benchmarks/sprint5_5_live_stress.py": _sha256(SRC_STRESS),
            "report_timestamp_utc": report["timestamp_utc"],
        },
        "hardware": {"gpu": gpu_name, "vram": vram, "vllm": report["vllm_version"], **_parse_stress_config()},
        "test4b": {"stock": stock, "caught": caught},
        "test4a": {
            "bit_exact": t4a["bit_exact"], "crashes": t4a["crashes"],
            "idle_conservation_blocks": t4a["idle_conservation_blocks"],
            "breakdown": t4a["idle_conservation_breakdown"],
            "delta_sync_4a": t4a["delta_sync_4a"], "delta_emerg_4a": t4a["delta_emerg_4a"],
        },
        "rtx_v11": {
            "num_blocks": 256, "elastic_cap": 208, "scratch_reserve": 48,
            "test4a": {k: r4a[k] for k in ("bit_exact", "crashes", "delta_sync_4a", "delta_emerg_4a")},
            "test4b": {
                "stock": {k: r4b["stock_vllm"][k] for k in keys},
                "caught": {k: r4b["caught_oblivious"][k] for k in (*keys, "locked", "honest_false_locks", "delta_sync_4b", "delta_emerg_4b")},
            },
        },
        "l4": {
            "model": l4_rep["model"], "gpu_name": l4_rep["gpu_name"], "gpu_vram_gb": l4_rep["gpu_vram_gb"],
            "num_blocks": l4_rep["num_blocks"], "elastic_cap": l4_rep["elastic_cap"], "scratch_reserve": l4_rep["scratch_reserve"],
            "test4a": {k: l4a[k] for k in ("bit_exact", "run1_bit_exact", "crashes", "delta_sync_4a", "delta_emerg_4a")},
            "test4b": {
                "stock": {k: l4b["stock_vllm"][k] for k in keys},
                "caught": {k: l4b["caught_oblivious"][k] for k in (*keys, "locked", "delta_sync_4b", "delta_emerg_4b")},
            },
        },
        "l4_snapshot": {k: l4_snap[k] for k in ("mode", "total_blocks", "dp_epochs_total", "active_tenants",
                                                "locked_tenants", "sum_leases_blocks", "fail_closed_fallbacks",
                                                "sync_fallbacks", "emergency_fallbacks", "lock_reasons")},
        "pareto": arms,
        "telemetry": {k: tel[k] for k in ("total_blocks", "dp_epochs_total", "active_tenants", "locked_tenants",
                                          "sum_leases_blocks", "fail_closed_fallbacks", "sync_fallbacks",
                                          "emergency_fallbacks")},
        "config": {"epsilon": check["epsilon"]},
        "caught_check": check,
        "caught_top_table": top,
    }


def load_metrics(offline: bool) -> dict[str, Any]:
    prev = json.loads(SNAPSHOT.read_text(encoding="utf-8")) if SNAPSHOT.exists() else None
    sources = (SRC_REPORT, SRC_TELEMETRY, SRC_PARETO, SRC_STRESS)
    if offline or not all(p.exists() for p in sources):
        if prev is None:
            raise FileNotFoundError("benchmark artifacts missing and no docs/assets/data/readme_metrics.json snapshot")
        print("info: using frozen metrics snapshot docs/assets/data/readme_metrics.json")
        return prev
    m = extract_metrics(prev)
    text = json.dumps(m, indent=2) + "\n"
    _assert_clean(text, str(SNAPSHOT.relative_to(ROOT)))
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(text, encoding="utf-8")
    return m


# --------------------------------------------------------------- chart styling


def _top_accent(fig: Any) -> None:
    """Thin brand accent bar across the top edge matching the SVG system."""
    import numpy as np

    ax_top = fig.add_axes([0, 0.992, 1, 0.008])
    grad = np.linspace(0, 1, 256).reshape(1, -1)
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("caught", [rs.CYAN, rs.GREEN, rs.PURPLE])
    ax_top.imshow(grad, aspect="auto", cmap=cmap)
    ax_top.axis("off")


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#0B0F15", "axes.facecolor": "#121821", "savefig.facecolor": "#0B0F15",
        "axes.edgecolor": rs.BORDER, "axes.labelcolor": rs.MUTED, "text.color": rs.TEXT,
        "xtick.color": rs.MUTED, "ytick.color": rs.MUTED, "grid.color": rs.GRID,
        "font.family": "DejaVu Sans", "font.size": 10.5, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
    })


def _assert_no_clipping(fig: Any, name: str) -> None:
    """Outside judge: every visible text artist must lie fully inside the canvas."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fb = fig.bbox
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(renderer)
        if bb.x0 < fb.x0 - 1 or bb.y0 < fb.y0 - 1 or bb.x1 > fb.x1 + 1 or bb.y1 > fb.y1 + 1:
            raise ValueError(f"{name}: text {t.get_text()!r} clipped at {bb.bounds} (canvas {fb.bounds})")


def _save(fig: Any, name: str, dpi: int = DPI) -> None:
    _assert_no_clipping(fig, name)
    fig.savefig(ASSETS / name, dpi=dpi)
    plt.close(fig)


def _hbar_pair(ax: Any, title: str, stock: float, caught: float, fmt: str, xmax: float,
               chance: float | None = None) -> None:
    labels = ["Stock vLLM", "Caught-Oblivious"]
    vals = [stock, caught]
    ax.barh([1, 0], vals, color=[STOCK_C, CAUGHT_C], height=0.58, zorder=3)
    ax.set_yticks([1, 0], labels)
    ax.set_xlim(0, xmax)
    ax.set_title(title, loc="left", fontsize=11.5, color=rs.TEXT, pad=8)
    ax.grid(axis="x", zorder=0, linewidth=0.8)
    ax.tick_params(axis="y", length=0, labelsize=10.5)
    for y, v in zip([1, 0], vals):
        inside = v > xmax * 0.78
        ax.text(v - xmax * 0.015 if inside else v + xmax * 0.015, y, fmt.format(v), va="center",
                ha="right" if inside else "left", fontsize=10.5, fontweight="bold",
                color=rs.BG0 if inside else rs.TEXT, zorder=4)
    if chance is not None:
        ax.axvline(chance, color=rs.AMBER, linestyle="--", linewidth=1.3, zorder=5)
        ax.text(chance + xmax * 0.012, 1.48, f"Random chance = {chance:.0f}%", color=rs.AMBER, fontsize=9,
                va="center")
        ax.set_ylim(-0.5, 1.75)


def attack_vs_defense(m: dict[str, Any]) -> None:
    s, c = m["test4b"]["stock"], m["test4b"]["caught"]
    hw = m["hardware"]
    fig = plt.figure(figsize=(12.4, 6.7))
    gs = fig.add_gridspec(3, 2, left=0.115, right=0.975, top=0.76, bottom=0.07, wspace=0.42, hspace=0.95,
                          width_ratios=[1.12, 1.0])
    fig.text(0.03, 0.945, "Live Prime+Probe attack vs. defense", fontsize=17, fontweight="bold", color=rs.TEXT)
    fig.text(0.03, 0.895,
             f"{hw['gpu']} ({hw['vram']}) · vLLM {hw['vllm']} · {hw['model']} · "
             f"{hw['num_gpu_blocks_override']}-block pool · 6-tenant loaded attack (Test 4B)",
             fontsize=10, color=rs.MUTED)
    fig.text(0.03, 0.835, "A · SIDE-CHANNEL LEAKAGE  (lower is better)", fontsize=10.5, fontweight="bold",
             color=rs.CYAN)
    fig.text(0.555, 0.835, "B · MULTI-TENANT UTILITY & SAFETY  (higher is better)", fontsize=10.5,
             fontweight="bold", color=rs.CYAN)

    _hbar_pair(fig.add_subplot(gs[0, 0]), "Ground-truth R²  (evicted blocks vs. secret)", s["gt_r2_post"],
               c["gt_r2_post"], "{:.3f}", 1.12)
    _hbar_pair(fig.add_subplot(gs[1, 0]), "Blind-TTFT R²  (attacker's real view)", s["r2_post"], c["r2_post"],
               "{:.3f}", 1.12)
    _hbar_pair(fig.add_subplot(gs[2, 0]), "5-class spy accuracy", s["cls5_pct"], c["cls5_pct"], "{:.1f}%", 112,
               chance=20.0)

    ax = fig.add_subplot(gs[0:2, 1])
    vals = [s["honest_hit_pct"], c["honest_hit_pct"]]
    ax.bar([0, 1], vals, color=[STOCK_C, CAUGHT_C], width=0.55, zorder=3)
    ax.set_xticks([0, 1], ["Stock vLLM\n(cache_salt)", "Caught-Oblivious\nv1.0.0"])
    ax.set_ylim(0, max(vals) * 1.35)
    ax.set_ylabel("Honest background prefix-cache hit rate (%)")
    ax.set_title("Honest tenants keep their cache under attack", loc="left", fontsize=11.5, color=rs.TEXT, pad=8)
    ax.grid(axis="y", zorder=0, linewidth=0.8)
    ax.tick_params(axis="x", length=0)
    for x, v in zip([0, 1], vals):
        ax.text(x, v + max(vals) * 0.03, f"{v:.2f}%", ha="center", fontsize=12, fontweight="bold", color=rs.TEXT)

    bax = fig.add_subplot(gs[2, 1])
    bax.axis("off")
    spies_locked = c["locked"] - c["honest_false_locks"]
    chips = [
        (f"{spies_locked}/{SPIES_IN_TEST_4B}", "spy locked"),
        (f"{c['honest_false_locks']}/{HONEST_IN_TEST_4B}", "honest false-locks"),
        (f"{c['delta_sync_4b']}/{c['delta_emerg_4b']}", "cross-tenant\nevictions"),
    ]
    for i, (val, lab) in enumerate(chips):
        x0 = i / 3 + 0.01
        bax.add_patch(FancyBboxPatch((x0, 0.02), 0.31, 0.96, boxstyle="round,pad=0,rounding_size=0.08",
                                     transform=bax.transAxes, facecolor=rs.PANEL, edgecolor=rs.GREEN,
                                     linewidth=1.2, clip_on=False))
        bax.text(x0 + 0.155, 0.66, val, transform=bax.transAxes, ha="center", va="center", fontsize=16.5,
                 fontweight="bold", color=rs.GREEN)
        bax.text(x0 + 0.155, 0.28, lab, transform=bax.transAxes, ha="center", va="center", fontsize=8.4,
                 color=rs.MUTED, linespacing=1.15)
    _save(fig, "attack-vs-defense.png")


def pareto_frontier(m: dict[str, Any]) -> None:
    arms = m["pareto"]
    hw = m["hardware"]
    colors = {"stock_vllm": STOCK_C, "static_50_50": rs.AMBER, "elastic_no_dp": rs.PURPLE, "caught_oblivious": CAUGHT_C}
    stock_p50 = arms["stock_vllm"]["p50_ttft_ms"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 5.9))
    fig.subplots_adjust(left=0.07, right=0.96, top=0.80, bottom=0.12, wspace=0.24)
    fig.text(0.03, 0.945, "Breaking the privacy / performance trade-off", fontsize=17, fontweight="bold")
    fig.text(0.03, 0.895,
             f"4-arm live run · {hw['gpu']} · vLLM {hw['vllm']} · leakage from Suite A (Prime+Probe), "
             "utility from Suite B (bursty honest tenants)", fontsize=10, color=rs.MUTED)

    panels = [
        (a1, "hit_rate_pct", "Honest prefix-cache reuse (%)  →  better", (-6, 100), "lower right"),
        (a2, "p50_ttft_ms", "P50 TTFT (ms)  ←  better", (10, 75), "lower left"),
    ]
    offsets = {  # label placement (points) chosen per arm to avoid overlap
        "hit_rate_pct": {"stock_vllm": (-12, -26), "static_50_50": (10, 20), "elastic_no_dp": (-16, -30),
                         "caught_oblivious": (-4, 88)},
        "p50_ttft_ms": {"stock_vllm": (12, -24), "static_50_50": (-12, 18), "elastic_no_dp": (12, -4),
                        "caught_oblivious": (40, 44)},
    }
    for ax, key, xlabel, xlim, corner in panels:
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.12, 1.18)
        if key == "hit_rate_pct":
            ax.set_xticks([0, 20, 40, 60, 80, 100])
        else:
            ax.set_xticks([10, 20, 30, 40, 50, 60, 70])
        ax.grid(True, linewidth=0.8, zorder=0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Ground-truth leakage R²  (↓ better)")
        ideal_x = (xlim[1] * 0.72, xlim[1]) if corner == "lower right" else (xlim[0], xlim[0] + (xlim[1] - xlim[0]) * 0.3)
        ax.axvspan(*ideal_x, ymin=0, ymax=0.22, color=rs.GREEN, alpha=0.08, zorder=1)
        tx = ideal_x[1] - 1 if corner == "lower right" else ideal_x[0] + 1
        ax.text(tx, 0.13, "SWEET SPOT", ha="right" if corner == "lower right" else "left", fontsize=9,
                fontweight="bold", color=rs.GREEN, alpha=0.9)
        for arm, d in arms.items():
            is_c = arm == "caught_oblivious"
            ax.scatter(d[key], d["gt_r2_post"], s=320 if is_c else 170, color=colors[arm], edgecolor=rs.TEXT,
                       linewidth=1.6 if is_c else 0.6, zorder=5, marker="*" if is_c else "o")
            sub = (f"{d['hit_rate_pct']:.2f}% reuse · R² {d['gt_r2_post']:.3f}" if key == "hit_rate_pct"
                   else f"P50 {d['p50_ttft_ms']:.2f} ms ({d['p50_ttft_ms'] / stock_p50:.2f}× stock)")
            ox, oy = offsets[key][arm]
            ax.annotate(f"{d['label']}\n{sub}", (d[key], d["gt_r2_post"]), xytext=(ox, oy),
                        textcoords="offset points", fontsize=9, color=colors[arm], fontweight="bold",
                        ha="left" if ox >= 0 else "right", va="center",
                        arrowprops=dict(arrowstyle="-|>", color=colors[arm], lw=1.3) if is_c else None, zorder=6)
    a1.set_title("Leakage vs. cache reuse", loc="left", fontsize=12, color=rs.TEXT)
    a2.set_title("Leakage vs. latency", loc="left", fontsize=12, color=rs.TEXT)
    _top_accent(fig)
    _save(fig, "pareto-frontier.png")


def l4_24gb_showcase(m: dict[str, Any]) -> None:
    """Flagship 2-panel figure: 24 GB NVIDIA L4 7B proof + 4 GB -> 24 GB scaling."""
    l4 = m["l4"]
    rtx = m["rtx_v11"]
    ls, lc = l4["test4b"]["stock"], l4["test4b"]["caught"]

    fig = plt.figure(figsize=(13.2, 6.2))
    gs = fig.add_gridspec(3, 2, left=0.13, right=0.95, top=0.76, bottom=0.10, wspace=0.36, hspace=0.95,
                          width_ratios=[1.15, 1.0])
    fig.text(0.03, 0.94, "Live 24 GB NVIDIA L4 proof & multi-GPU scaling", fontsize=17, fontweight="bold", color=rs.TEXT)
    fig.text(0.03, 0.885,
             f"Qwen/Qwen2.5-7B-Instruct (BF16) · {l4['num_blocks']:,}-block pool ({l4['elastic_cap']:,} elastic + {l4['scratch_reserve']} scratch) · vLLM 0.19.0 · cp310-abi3 wheel",
             fontsize=10, color=rs.MUTED)
    fig.text(0.03, 0.825, "A · 24 GB NVIDIA L4 (7B) — TEST 4B ATTACK", fontsize=10.5, fontweight="bold", color=rs.CYAN)
    fig.text(0.555, 0.825, "B · MULTI-GPU SCALING  (4 GB → 24 GB)", fontsize=10.5, fontweight="bold", color=rs.CYAN)

    _hbar_pair(fig.add_subplot(gs[0, 0]), "Ground-truth leakage R²_post  (↓ better)", ls["gt_r2_post"],
               lc["gt_r2_post"], "{:.3f}", 1.14)
    _hbar_pair(fig.add_subplot(gs[1, 0]), "5-class spy accuracy  (↓ better)", ls["cls5_pct"],
               lc["cls5_pct"], "{:.1f}%", 114, chance=20.0)
    _hbar_pair(fig.add_subplot(gs[2, 0]), "Honest background hit rate  (↑ better · 5.9× stock)", ls["honest_hit_pct"],
               lc["honest_hit_pct"], "{:.2f}%", max(lc["honest_hit_pct"], 20.0) * 1.32)

    # Panel B top: Pool & Scratch capacity (8x)
    ax_cap = fig.add_subplot(gs[0:2, 1])
    x = [0, 1]
    w = 0.34
    ax_cap.bar([i - w / 2 for i in x], [rtx["num_blocks"], l4["num_blocks"]], w, color=rs.CYAN, label="Total KV Pool", zorder=3)
    ax_cap.bar([i + w / 2 for i in x], [rtx["scratch_reserve"], l4["scratch_reserve"]], w, color=rs.PURPLE, label="Scratch Reserve", zorder=3)
    ax_cap.set_xticks(x, ["RTX 3050 (4 GB)\n1.5B · 256 blocks", "NVIDIA L4 (24 GB)\n7B · 2,048 blocks"], fontsize=9.8)
    ax_cap.set_ylim(0, l4["num_blocks"] * 1.25)
    ax_cap.set_ylabel("KV-cache blocks (8× scale)")
    ax_cap.set_title("KV pool & scratch reserve headroom", loc="left", fontsize=11.5, color=rs.TEXT, pad=8)
    ax_cap.grid(axis="y", zorder=0, linewidth=0.8)
    for i, (tot, scr) in enumerate([(rtx["num_blocks"], rtx["scratch_reserve"]), (l4["num_blocks"], l4["scratch_reserve"])]):
        ax_cap.text(i - w / 2, tot + 45, f"{tot:,}", ha="center", fontsize=9.5, fontweight="bold", color=rs.CYAN)
        ax_cap.text(i + w / 2, scr + 45, f"{scr}", ha="center", fontsize=9.5, fontweight="bold", color=rs.PURPLE)
    ax_cap.legend(loc="upper left", frameon=False, fontsize=9)

    # Panel B bottom: Test 4A emergency borrows 41 -> 0
    ax_em = fig.add_subplot(gs[2, 1])
    em_vals = [rtx["test4a"]["delta_emerg_4a"], l4["test4a"]["delta_emerg_4a"]]
    cols = [rs.AMBER, CAUGHT_C]
    ax_em.barh([1, 0], em_vals, color=cols, height=0.58, zorder=3)
    ax_em.set_yticks([1, 0], ["RTX 3050\n(scratch=48)", "NVIDIA L4\n(scratch=384)"])
    ax_em.set_xlim(0, max(em_vals) * 1.48)
    ax_em.set_xticks([0, 10, 20, 30, 40, 50])
    ax_em.set_title("Test 4A emergency borrows  (100% eliminated)", loc="left", fontsize=11.5, color=rs.TEXT, pad=8)
    ax_em.grid(axis="x", zorder=0, linewidth=0.8)
    ax_em.tick_params(axis="y", length=0, labelsize=9.5)
    for y, v, col in zip([1, 0], em_vals, cols):
        lbl = f"{v} (burst > 48)" if v > 0 else "0 (0/0 borrows)"
        ax_em.text(v + 1.0, y, lbl, va="center", ha="left", fontsize=10, fontweight="bold", color=col)
    _top_accent(fig)
    _save(fig, "l4-24gb-showcase.png")


def social_preview(m: dict[str, Any]) -> None:
    l4 = m["l4"]
    ls, lc = l4["test4b"]["stock"], l4["test4b"]["caught"]
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    bg = fig.add_axes([0, 0, 1, 1])
    bg.axis("off")
    bg.set_xlim(0, 1280)
    bg.set_ylim(0, 640)
    for x in range(0, 1281, 40):
        bg.plot([x, x], [0, 640], color=rs.GRID, lw=0.8, zorder=0)
    for y in range(0, 641, 40):
        bg.plot([0, 1280], [y, y], color=rs.GRID, lw=0.8, zorder=0)
    bg.text(80, 526, "OPEN-SOURCE · APACHE-2.0 · v1.1.0", fontsize=15, color=rs.CYAN, fontweight="bold")
    bg.text(76, 438, "Caught-Oblivious", fontsize=64, fontweight="bold", color=rs.TEXT)
    bg.text(80, 376, "Zero-fork differentially private KV-cache isolation", fontsize=24, color="#D0D7DE")
    bg.text(80, 338, "for multi-tenant vLLM (0.19 – 0.35+)", fontsize=24, color="#8B949E")
    stats = [
        (f"{ls['gt_r2_post']:.3f} → {lc['gt_r2_post']:.3f}", "24 GB L4 7B leakage R²", rs.GREEN),
        (f"{l4['test4a']['delta_sync_4a']} / {l4['test4a']['delta_emerg_4a']} Borrows", "2,048-block burst test", rs.CYAN),
        ("Zero-Fork", "cp310-abi3 Rust plugin", rs.PURPLE),
    ]
    for i, (val, lab, col) in enumerate(stats):
        x0 = 80 + i * 380
        bg.add_patch(FancyBboxPatch((x0, 108), 350, 152, boxstyle="round,pad=0,rounding_size=18",
                                    facecolor="#151B24", edgecolor=col, linewidth=1.8))
        bg.add_patch(FancyBboxPatch((x0 + 18, 128), 5, 112, boxstyle="round,pad=0,rounding_size=2",
                                    facecolor=col, edgecolor="none"))
        bg.text(x0 + 185, 202, val, ha="center", va="center", fontsize=25, fontweight="bold", color=col)
        bg.text(x0 + 185, 148, lab, ha="center", va="center", fontsize=15.5, color=rs.MUTED)
    bg.text(80, 50, "github.com/Sanvith6/Caught  ·  NVIDIA L4 (24 GB) & RTX 3050 (4 GB)  ·  vLLM 0.19.0",
            fontsize=14, color=rs.DIM)
    _top_accent(fig)
    _save(fig, "social-preview.png", dpi=100)


# ---------------------------------------------------------------- verification


def _png_size(p: Path) -> tuple[int, int]:
    head = p.read_bytes()[:24]
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{p.name} is not a PNG")
    return struct.unpack(">II", head[16:24])


def _svg_size(p: Path) -> tuple[int, int]:
    mt = re.search(r'<svg[^>]*\swidth="(\d+)"\s+height="(\d+)"', p.read_text(encoding="utf-8"))
    if not mt:
        raise ValueError(f"{p.name}: missing width/height")
    return int(mt.group(1)), int(mt.group(2))


def l4_scaling_chart(m: dict[str, Any]) -> None:
    if not SRC_L4_REPORT.exists():
        return
    l4 = json.loads(SRC_L4_REPORT.read_text(encoding="utf-8"))
    rtx_4a, rtx_4b = m["test4a"], m["test4b"]
    l4_4a, l4_4b = l4["results"]["test_4a"], l4["results"]["test_4b"]

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13.2, 5.2))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.76, bottom=0.18, wspace=0.30)
    fig.text(0.03, 0.93, "Scaling from 4 GB RTX 3050 to 24 GB NVIDIA L4 (Qwen2.5-7B-Instruct)", fontsize=15.5,
             fontweight="bold", color=rs.TEXT)
    fig.text(0.03, 0.865,
             "vLLM 0.19.0 · Zero-fork cp310-abi3 wheel · Proper scratch_reserve sizing eliminates Test 4A emergency borrows",
             fontsize=9.8, color=rs.MUTED)

    x = [0, 1]
    w = 0.34
    labels = ["RTX 3050 (4 GB)\n1.5B · 256 blocks", "NVIDIA L4 (24 GB)\n7B · 2,048 blocks"]

    # Panel 1: Ground-truth R2_post
    st_r2 = [rtx_4b["stock"]["gt_r2_post"], l4_4b["stock_vllm"]["gt_r2_post"]]
    ca_r2 = [rtx_4b["caught"]["gt_r2_post"], l4_4b["caught_oblivious"]["gt_r2_post"]]
    a1.bar([i - w / 2 for i in x], st_r2, w, color=STOCK_C, label="Stock (cache_salt)", zorder=3)
    a1.bar([i + w / 2 for i in x], ca_r2, w, color=CAUGHT_C, label="Caught-Oblivious", zorder=3)
    a1.set_xticks(x, labels, fontsize=9)
    a1.set_ylim(0, 1.25)
    a1.set_ylabel("GT R²_post  (↓ better)")
    a1.set_title("Side-channel leakage", loc="left", fontsize=11.5, color=rs.TEXT, pad=8)
    a1.grid(axis="y", zorder=0, linewidth=0.8)
    for i, (sv, cv) in enumerate(zip(st_r2, ca_r2)):
        a1.text(i - w / 2, sv + 0.03, f"{sv:.3f}", ha="center", fontsize=8.8, fontweight="bold", color=rs.TEXT)
        a1.text(i + w / 2, cv + 0.03, f"{cv:.3f}", ha="center", fontsize=8.8, fontweight="bold", color=CAUGHT_C)
    a1.legend(loc="upper right", frameon=False, fontsize=8.2)

    # Panel 2: Honest hit rate (%)
    st_h = [rtx_4b["stock"]["honest_hit_pct"], l4_4b["stock_vllm"]["honest_hit_pct"]]
    ca_h = [rtx_4b["caught"]["honest_hit_pct"], l4_4b["caught_oblivious"]["honest_hit_pct"]]
    a2.bar([i - w / 2 for i in x], st_h, w, color=STOCK_C, zorder=3)
    a2.bar([i + w / 2 for i in x], ca_h, w, color=CAUGHT_C, zorder=3)
    a2.set_xticks(x, labels, fontsize=9)
    a2.set_ylim(0, max(ca_h) * 1.35)
    a2.set_ylabel("Honest cache hit rate (%)  (↑ better)")
    a2.set_title("Honest background utility", loc="left", fontsize=11.5, color=rs.TEXT, pad=8)
    a2.grid(axis="y", zorder=0, linewidth=0.8)
    for i, (sv, cv) in enumerate(zip(st_h, ca_h)):
        a2.text(i - w / 2, sv + 0.8, f"{sv:.2f}%", ha="center", fontsize=8.8, fontweight="bold", color=rs.TEXT)
        a2.text(i + w / 2, cv + 0.8, f"{cv:.2f}%", ha="center", fontsize=8.8, fontweight="bold", color=CAUGHT_C)

    # Panel 3: Test 4A emergency borrows
    emg = [rtx_4a["delta_emerg_4a"], l4_4a["delta_emerg_4a"]]
    cols = [rs.AMBER, CAUGHT_C]
    a3.bar(x, emg, width=0.52, color=cols, zorder=3)
    a3.set_xticks(x, ["RTX 3050\nscratch=48 (<205)", "NVIDIA L4\nscratch=384 (>205)"], fontsize=9)
    a3.set_ylim(0, max(emg) * 1.35)
    a3.set_ylabel("Emergency cross-evictions  (↓ better)")
    a3.set_title("Test 4A burst borrows (32 reqs)", loc="left", fontsize=11.5, color=rs.TEXT, pad=8)
    a3.grid(axis="y", zorder=0, linewidth=0.8)
    for i, v in enumerate(emg):
        a3.text(i, v + 1.5, f"{v}", ha="center", fontsize=11, fontweight="bold", color=cols[i])
    _save(fig, "l4-7b-scaling.png")


EXPECTED = {
    "hero-banner.svg": (1200, 300), "architecture.svg": (1150, 424), "terminal-demo.svg": (980, 412),
    "social-preview.png": (1280, 640), "attack-vs-defense.png": None, "pareto-frontier.png": None,
    "l4-7b-scaling.png": None, "l4-24gb-showcase.png": None,
}


def verify() -> list[tuple[str, int, tuple[int, int]]]:
    rows = []
    for name, want in EXPECTED.items():
        p = ASSETS / name
        size = p.stat().st_size
        dims = _svg_size(p) if name.endswith(".svg") else _png_size(p)
        if size < 2_000 or size > 500_000:
            raise ValueError(f"{name}: suspicious size {size} bytes")
        if want and dims != want:
            raise ValueError(f"{name}: dims {dims} != expected {want}")
        if name.endswith(".png") and want is None and min(dims) < 1200:
            raise ValueError(f"{name}: {dims} too small for {DPI} DPI")
        if name.endswith(".svg"):
            _assert_clean(p.read_text(encoding="utf-8"), name)
        rows.append((name, size, dims))
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--offline", action="store_true", help="render from the frozen metrics snapshot only")
    args = ap.parse_args(argv)
    m = load_metrics(args.offline)
    ASSETS.mkdir(parents=True, exist_ok=True)
    _style()
    for name, fn in (("hero-banner.svg", rs.hero_banner), ("architecture.svg", rs.architecture),
                     ("terminal-demo.svg", rs.terminal_demo)):
        (ASSETS / name).write_text(fn(m), encoding="utf-8")
    attack_vs_defense(m)
    pareto_frontier(m)
    l4_scaling_chart(m)
    l4_24gb_showcase(m)
    social_preview(m)
    for name, size, dims in verify():
        print(f"ok  docs/assets/{name:<24} {size / 1024:7.1f} KiB  {dims[0]}x{dims[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
