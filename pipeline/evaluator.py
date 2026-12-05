"""OpenEvolve 0.4.1 evaluate(program_path) Tier 1 entry point."""

import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUFFIX = ".dll" if os.name == "nt" else ".so"
PERCENTS = (1, 5, 15)
CELL_FIELDS = {"policy", "percent", "capacity", "requests", "hits", "misses", "evictions", "get_requests", "get_misses", "scan_requests", "scan_misses", "overall_miss_ratio", "get_miss_ratio", "scan_miss_ratio", "bypasses", "scan_bypasses", "get_bypasses", "scan_bypass_rate_on_scan", "scan_bypass_rate_on_get", "forced_evictions", "max_probes", "hot_path_allocations"}


def sha256(path: Path) -> str:
    hashed = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hashed.update(chunk)
    return hashed.hexdigest()


def run(command: list[str], timeout: float) -> str:
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    env = os.environ.copy()
    env.setdefault("RUSTUP_TOOLCHAIN", "stable")
    child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, creationflags=flags, start_new_session=os.name != "nt")
    try:
        stdout, stderr = child.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(child.pid)], capture_output=True, check=False)
        else:
            os.killpg(child.pid, signal.SIGKILL)
        child.communicate()
        raise ValueError("subprocess timeout") from exc
    if child.returncode or len(stdout) > 1_000_000 or len(stderr) > 1_000_000:
        raise ValueError(f"subprocess failed: {stderr[:200]}")
    return stdout


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json(text: str) -> dict:
    result = json.loads(text, object_pairs_hook=unique_pairs,
                        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    if not isinstance(result, dict) or set(result) != {"schema_version", "unique_pages", "cells"}:
        raise ValueError("invalid report envelope")
    if result["schema_version"] != 2 or type(result["unique_pages"]) is not int or result["unique_pages"] <= 0:
        raise ValueError("invalid report version or working set")
    if not isinstance(result["cells"], list):
        raise ValueError("cells must be a list")
    for cell in result["cells"]:
        if not isinstance(cell, dict) or set(cell) - CELL_FIELDS:
            raise ValueError("unknown report cell field")
        for key, value in cell.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("nonfinite report value")
            if key not in {"policy", "overall_miss_ratio", "get_miss_ratio", "scan_miss_ratio", "scan_bypass_rate_on_scan", "scan_bypass_rate_on_get"} and type(value) is not int:
                raise ValueError("counter must be integer")
        needed = {"policy", "percent", "capacity", "requests", "hits", "misses", "evictions", "max_probes"} if cell.get("policy") == "candidate" else {"policy", "percent", "capacity", "requests", "hits", "misses", "evictions"}
        if not needed.issubset(cell):
            raise ValueError("missing report cell field")
        if cell["requests"] <= 0 or cell["misses"] < 0 or cell["hits"] < 0 or cell["hits"] + cell["misses"] != cell["requests"]:
            raise ValueError("inconsistent hit and miss counters")
        if cell["capacity"] != max(1, result["unique_pages"] * cell["percent"] // 100):
            raise ValueError("capacity mismatch")
        if cell["policy"] == "candidate":
            if cell.get("max_probes", 17) > 16 or cell.get("max_probes", -1) < 0 or cell.get("hot_path_allocations") != 0:
                raise ValueError("probe or allocation budget violated")
    return result


def cells(report: dict, policies: set[str]) -> dict[tuple[str, int], dict]:
    expected = {(name, percent) for name in policies for percent in PERCENTS}
    actual = {}
    for cell in report["cells"]:
        key = cell["policy"], cell["percent"]
        if key in actual:
            raise ValueError("duplicate evaluation cell")
        actual[key] = cell
    if set(actual) != expected:
        raise ValueError("missing or extra evaluation cells")
    return actual


def train_rows() -> list[dict]:
    manifest = Path(os.environ.get("CAUGHT_SPLITS_MANIFEST", ROOT / "manifests/splits.toml"))
    data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or data.get("hash") != "sha256":
        raise ValueError("split manifest version mismatch")
    seen_groups = set()
    seen_sources = set()
    for split in ("train", "validation", "locked_holdout"):
        entries = data[split]["traces"]
        groups = {entry["source_group"] for entry in entries}
        sources = {entry["source_sha256"] for entry in entries}
        if len(groups) != data[split]["group_count"] or seen_groups & groups or seen_sources & sources:
            raise ValueError("manifest lineage overlap or group count mismatch")
        seen_groups.update(groups)
        seen_sources.update(sources)
    rows = data["train"]["traces"]
    if len({row["source_group"] for row in rows}) < 3:
        raise ValueError("training needs three independent families")
    for row in rows:
        if sha256(ROOT / row["path"]) != row["sha256"]:
            raise ValueError("train trace digest mismatch")
    return rows


def executable(name: str) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    override = os.environ.get("CAUGHT_" + name.upper().replace("-", "_"))
    path = Path(override) if override else ROOT / "target/release" / (name + suffix)
    if not path.is_file():
        raise ValueError(f"missing executable: {path}")
    return path


def evaluate(program_path: str) -> dict[str, float]:
    """Evaluate safely and append one auditable outcome for each candidate call."""
    started = time.perf_counter()
    try:
        metrics = _evaluate(Path(program_path))
        category = "accepted" if metrics["eligible_for_promotion"] else "regression_rejected"
        message = "" if category == "accepted" else "Train regression exceeds 2% promotion gate"
        result = metrics
    except Exception as exc:
        message = str(exc)
        category = next((name for marker, name in (("[ast_rejected]", "ast_rejected"),
            ("[compile_failed]", "compile_failed"), ("[probe_cap]", "probe_cap"),
            ("[alloc_violation]", "alloc_violation"), ("[timeout]", "timeout"))
            if message.startswith(marker)), "compile_failed")
        result = {"error": 0.0, "failure_category": category, "error_message": message}
        print(f"candidate {category}: {message}", file=sys.stderr)
    record = {"time": time.time(), "program_path": str(program_path),
              "category": category, "error": message,
              "elapsed_seconds": time.perf_counter() - started}
    audit = Path(os.environ.get("CAUGHT_EVOLVE_AUDIT", ROOT / "target/evolve-audit.jsonl"))
    audit.parent.mkdir(parents=True, exist_ok=True)
    with audit.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
    return result


def _evaluate(source: Path) -> dict[str, float]:
    started = time.perf_counter()
    try:
        rows = train_rows()
    except Exception as exc:
        raise ValueError(f"[ast_rejected] manifest: {exc}") from exc
    builder, verifier = executable("policy-build"), executable("verifier")
    cache = Path(os.environ.get("CAUGHT_EVAL_CACHE", ROOT / "target/eval-cache"))
    cache.mkdir(parents=True, exist_ok=True)
    compiler = run(["rustc", "--version"], timeout=2).strip()
    build_key = hashlib.sha256((sha256(source) + sha256(builder) + compiler).encode()).hexdigest()
    library = cache / (build_key + SUFFIX)
    if not library.exists():
        try:
            run([str(builder), "--source", str(source.resolve()), "--out", str(library)], timeout=10)
        except Exception as exc:
            message = str(exc)
            category = "timeout" if "timeout" in message.lower() else ("ast_rejected" if "whitelist" in message.lower() or "policy must" in message.lower() else "compile_failed")
            raise ValueError(f"[{category}] {message}") from exc
    gains = []
    max_regression = 0.0
    eligible_for_promotion = True
    verifier_hash = sha256(verifier)
    diagnostics = []
    for row in rows:
        trace = ROOT / row["path"]
        baseline_key = hashlib.sha256((verifier_hash + row["sha256"] + "baseline-v2").encode()).hexdigest()
        baseline_path = cache / (baseline_key + ".json")
        if baseline_path.exists():
            baseline = strict_json(baseline_path.read_text(encoding="utf-8"))
        else:
            text = run([str(verifier), "baseline", str(trace)], timeout=12)
            baseline = strict_json(text)
            baseline_path.write_text(text, encoding="utf-8")
        baseline_cells = cells(baseline, {"belady", "lru", "sieve", "s3fifo", "scanguard"})
        try:
            candidate = strict_json(run([str(verifier), "eval", "--policy", str(library), "--trace", str(trace)], timeout=10))
        except Exception as exc:
            message = str(exc)
            category = "timeout" if "timeout" in message.lower() else ("alloc_violation" if "allocation" in message.lower() else ("probe_cap" if "probe" in message.lower() else "compile_failed"))
            raise ValueError(f"[{category}] {message}") from exc
        candidate_cells = cells(candidate, {"candidate"})
        if candidate["unique_pages"] != baseline["unique_pages"]:
            raise ValueError("working-set mismatch")
        for percent in PERCENTS:
            candidate_cell = candidate_cells["candidate", percent]
            c = candidate_cell["misses"]
            b = min(baseline_cells["sieve", percent]["misses"], baseline_cells["s3fifo", percent]["misses"])
            if 100 * c > 102 * b:
                eligible_for_promotion = False
                max_regression = max(max_regression, (c - b) / max(1, b))
            gains.append(0.0 if b == 0 else 1.0 - c / b)
            sieve_misses = baseline_cells["sieve", percent]["misses"]
            s3fifo_misses = baseline_cells["s3fifo", percent]["misses"]
            diagnostics.append({"trace": row["source_id"], "percent": percent,
                "gain_vs_sieve": 1.0 - c / sieve_misses if sieve_misses else 0.0,
                "gain_vs_s3fifo": 1.0 - c / s3fifo_misses if s3fifo_misses else 0.0,
                "misses": c, "sieve_misses": sieve_misses, "s3fifo_misses": s3fifo_misses,
                "bypasses": candidate_cell["bypasses"], "evictions": candidate_cell["evictions"],
                "probe_ceiling_hits": candidate_cell["forced_evictions"],
                "max_probes": candidate_cell["max_probes"]})
    fitness = (0.8 * (sum(gains) / len(gains)) + 0.2 * min(gains)) if eligible_for_promotion else -1.0 - max_regression
    return {"combined_score": fitness, "eligible_for_promotion": eligible_for_promotion,
            "max_regression": max_regression, "tier1_seconds": time.perf_counter() - started,
            "diagnostics_json": json.dumps(diagnostics, sort_keys=True, separators=(",", ":"))}


def admit_candidate(_snapshot, candidate, _island: int) -> bool:
    """Safe policies can breed; compile/runtime failures never enter islands."""
    metrics = candidate.metrics
    return "error" not in metrics and "timeout" not in metrics and math.isfinite(metrics.get("combined_score", math.nan))
