"""Fail-closed Tier 2 CPU qualification and one-shot holdout opening."""

import argparse
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import tomllib
from pathlib import Path

from pipeline.evaluator import ROOT, executable, run, sha256, strict_json, cells

PERCENTS = (1, 5, 15)
SEED = 20261204
TRIALS = 20
BOOTSTRAPS = 10_000


def load_manifest(path: Path) -> dict:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or data.get("hash") != "sha256":
        raise ValueError("invalid split manifest")
    groups = set()
    digests = set()
    for split in ("train", "validation", "locked_holdout"):
        rows = data[split]["traces"]
        if len({row["source_group"] for row in rows}) != data[split]["group_count"]:
            raise ValueError("invalid group count")
        for row in rows:
            if row["source_group"] in groups or row["source_sha256"] in digests:
                raise ValueError("cross-split lineage overlap")
            groups.add(row["source_group"])
            digests.add(row["source_sha256"])
            if split != "locked_holdout" and sha256(ROOT / row["path"]) != row["sha256"]:
                raise ValueError("trace digest mismatch")
    return data


def strict_bench(text: str, policy: str, percent: int, repeats: int) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate bench key")
            result[key] = value
        return result
    row = json.loads(text, object_pairs_hook=unique,
                     parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    expected = {"schema_version", "policy", "lookup", "percent", "capacity", "requests",
                "repeats", "misses", "cpu_ns", "ns_per_request", "max_probes", "hot_path_allocations"}
    if set(row) != expected or row["schema_version"] != 1 or row["policy"] != policy \
            or row["lookup"] != "resident" or row["percent"] != percent or row["repeats"] != repeats:
        raise ValueError("invalid bench report")
    if any(type(row[key]) is not int or row[key] < 0 for key in
           ("capacity", "requests", "misses", "cpu_ns", "max_probes", "hot_path_allocations")):
        raise ValueError("invalid bench count")
    if row["requests"] == 0 or row["cpu_ns"] < 200_000_000 or row["misses"] > row["requests"]:
        raise ValueError("missing CPU sample or invalid misses")
    if not math.isfinite(row["ns_per_request"]) or row["ns_per_request"] <= 0:
        raise ValueError("invalid CPU rate")
    if abs(row["ns_per_request"] - row["cpu_ns"] / (row["requests"] * repeats)) > 1e-6:
        raise ValueError("inconsistent CPU rate")
    if row["max_probes"] > 16 or row["hot_path_allocations"] != 0:
        raise ValueError("policy resource budget violation")
    return row


def upper_bound(ratios: list[float]) -> float:
    if len(ratios) != TRIALS or any(not math.isfinite(x) or x <= 0 for x in ratios):
        raise ValueError("incomplete paired trials")
    generator = random.Random(SEED)
    samples = sorted(statistics.median(generator.choices(ratios, k=TRIALS)) for _ in range(BOOTSTRAPS))
    return samples[math.ceil(0.95 * BOOTSTRAPS) - 1]


def pin_one_cpu() -> dict:
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        handle = kernel.GetCurrentProcess()
        process_mask = ctypes.c_size_t()
        system_mask = ctypes.c_size_t()
        if not kernel.GetProcessAffinityMask(handle, ctypes.byref(process_mask), ctypes.byref(system_mask)):
            raise OSError("cannot read CPU affinity")
        chosen = process_mask.value & -process_mask.value
        if not kernel.SetProcessAffinityMask(handle, chosen):
            raise OSError("cannot pin CPU")
        return {"logical_cpu_mask": chosen, "original_mask": process_mask.value}
    allowed = os.sched_getaffinity(0)
    chosen = min(allowed)
    os.sched_setaffinity(0, {chosen})
    return {"logical_cpu": chosen, "original_cpus": sorted(allowed)}


def machine() -> dict:
    cpu = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
        power = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, check=True).stdout.strip()
    else:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            cpu = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                        if line.startswith("model name")), cpu)
        governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        power = governor.read_text().strip() if governor.exists() else "unavailable"
    return {"cpu_model": cpu, "os": platform.platform(), "power_mode": power,
            "rustc": run(["rustc", "-Vv"], 5).strip(), "affinity": pin_one_cpu()}


def bench(verifier: Path, policy: str, trace: Path, percent: int, library: Path | None,
          repeats: int) -> dict:
    command = [str(verifier), "bench", "--policy", policy, "--trace", str(trace),
               "--percent", str(percent), "--lookup", "resident", "--library",
               str(library) if library else "-", "--repeats", str(repeats)]
    return strict_bench(run(command, max(15, repeats * 5)), policy, percent, repeats)


def build(source: Path) -> Path:
    output = ROOT / "target/qualification" / (sha256(source) + (".dll" if os.name == "nt" else ".so"))
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        run([str(executable("policy-build")), "--source", str(source), "--out", str(output)], 10)
    return output


def qualify(manifest_path: Path, shortlist_path: Path, output: Path, repeats: int) -> dict:
    manifest = load_manifest(manifest_path)
    shortlist = tomllib.loads(shortlist_path.read_text(encoding="utf-8"))
    entries = shortlist.get("candidate", [])
    if shortlist.get("schema_version") != 1 or shortlist.get("split") != "validation" \
            or shortlist.get("top_k") != len(entries) or not entries:
        raise ValueError("shortlist must predeclare Validation top-K")
    verifier = executable("verifier")
    hardware = machine()
    results = []
    for entry in entries:
        source = ROOT / entry["source"]
        if sha256(source) != entry["sha256"]:
            raise ValueError("shortlist source digest changed")
        library = build(source)
        candidate = {"name": entry["name"], "source": entry["source"], "source_sha256": sha256(source),
                     "binary_sha256": sha256(library), "library": str(library), "cells": [],
                     "validation_gains": [], "validation_cells": []}
        for row in manifest["validation"]["traces"]:
            trace = ROOT / row["path"]
            reference = cells(strict_json(run([str(verifier), "baseline", str(trace)], 900)),
                              {"belady", "lru", "sieve", "s3fifo", "scanguard"})
            proposed_report = cells(strict_json(run([str(verifier), "eval", "--policy", str(library),
                                                     "--trace", str(trace)], 120)), {"candidate"})
            for percent in PERCENTS:
                proposed_misses = proposed_report["candidate", percent]["misses"]
                stronger = min(reference["sieve", percent]["misses"],
                               reference["s3fifo", percent]["misses"])
                if 100 * proposed_misses > 102 * stronger:
                    raise ValueError(f"Validation regression >2%: {entry['name']} {row['source_id']} {percent}%")
                candidate["validation_gains"].append(0 if stronger == 0 else 1 - proposed_misses / stronger)
                candidate["validation_cells"].append({"trace": row["source_id"], "percent": percent,
                                                      "candidate_misses": proposed_misses,
                                                      "stronger_baseline_misses": stronger})
                # Warm up both code paths, then alternate their execution order in each pair.
                baseline = bench(verifier, "sieve", trace, percent, None, repeats)
                proposed = bench(verifier, "candidate", trace, percent, library, repeats)
                if baseline["capacity"] != proposed["capacity"] or baseline["requests"] != proposed["requests"]:
                    raise ValueError("mismatched benchmark cell")
                pairs = []
                for trial in range(TRIALS):
                    if trial % 2:
                        proposed = bench(verifier, "candidate", trace, percent, library, repeats)
                        baseline = bench(verifier, "sieve", trace, percent, None, repeats)
                    else:
                        baseline = bench(verifier, "sieve", trace, percent, None, repeats)
                        proposed = bench(verifier, "candidate", trace, percent, library, repeats)
                    if pairs and baseline["misses"] != pairs[0]["sieve_misses"]:
                        raise ValueError("nondeterministic SIEVE misses")
                    pairs.append({"sieve_cpu_ns": baseline["cpu_ns"], "candidate_cpu_ns": proposed["cpu_ns"],
                                  "sieve_ns_per_request": baseline["ns_per_request"],
                                  "candidate_ns_per_request": proposed["ns_per_request"],
                                  "sieve_misses": baseline["misses"], "candidate_misses": proposed["misses"]})
                ratios = [pair["candidate_cpu_ns"] / pair["sieve_cpu_ns"] for pair in pairs]
                bound = upper_bound(ratios)
                candidate["cells"].append({"trace": row["source_id"], "trace_sha256": row["sha256"],
                                           "percent": percent, "repeats": repeats, "pairs": pairs,
                                           "median_ratio": statistics.median(ratios), "upper_95": bound,
                                           "cpu_eligible": bound <= 1.2})
        candidate["eligible"] = all(cell["cpu_eligible"] for cell in candidate["cells"])
        results.append(candidate)
    report = {"schema_version": 1, "trials": TRIALS, "bootstrap_seed": SEED, "bootstrap_samples": BOOTSTRAPS,
              "machine": hardware, "manifest_sha256": sha256(manifest_path),
              "shortlist_sha256": sha256(shortlist_path), "verifier_sha256": sha256(verifier),
              "candidates": results}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return report


def freeze(report_path: Path, manifest_path: Path, shortlist_path: Path, output: Path) -> dict:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["manifest_sha256"] != sha256(manifest_path) or report["shortlist_sha256"] != sha256(shortlist_path) \
            or report["verifier_sha256"] != sha256(executable("verifier")):
        raise ValueError("qualification inputs changed")
    eligible = []
    for item in report["candidates"]:
        if len(item.get("validation_cells", [])) != len(item["cells"]) or any(
                100 * cell["candidate_misses"] > 102 * cell["stronger_baseline_misses"]
                for cell in item["validation_cells"]):
            raise ValueError("Validation regression in qualification report")
        bounds = []
        for cell in item["cells"]:
            pairs = cell["pairs"]
            if len(pairs) != TRIALS or any(pair["sieve_cpu_ns"] < 200_000_000 or
                                           pair["candidate_cpu_ns"] < 200_000_000 for pair in pairs):
                raise ValueError("incomplete qualification trials")
            bound = upper_bound([pair["candidate_cpu_ns"] / pair["sieve_cpu_ns"] for pair in pairs])
            if abs(bound - cell["upper_95"]) > 1e-12 or cell["cpu_eligible"] != (bound <= 1.2):
                raise ValueError("qualification bound mismatch")
            bounds.append(bound)
        if item["eligible"] != all(bound <= 1.2 for bound in bounds):
            raise ValueError("qualification eligibility mismatch")
        if item["eligible"]:
            eligible.append(item)
    if not eligible:
        raise ValueError("no CPU-qualified candidate")
    winner = eligible[0]
    # Shortlist order is predeclared Validation rank; select its first eligible member.
    source = ROOT / winner["source"]
    binary = Path(winner["library"])
    if sha256(source) != winner["source_sha256"] or sha256(binary) != winner["binary_sha256"]:
        raise ValueError("finalist changed")
    lock = {"schema_version": 1, "status": "qualified", "source": str(source),
            "source_sha256": sha256(source), "binary": str(binary), "binary_sha256": sha256(binary),
            "splits_path": str(manifest_path.resolve()), "splits_sha256": sha256(manifest_path),
            "shortlist_path": str(shortlist_path.resolve()), "shortlist_sha256": sha256(shortlist_path),
            "qualification_path": str(report_path.resolve()),
            "qualification_sha256": sha256(report_path), "verifier_sha256": sha256(executable("verifier")),
            "sources_path": str((ROOT / "manifests/sources.toml").resolve()),
            "sources_sha256": sha256(ROOT / "manifests/sources.toml")}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(lock, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return lock


def holdout(lock_path: Path, manifest_path: Path, output: Path) -> dict:
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("status") != "qualified" or lock["splits_path"] != str(manifest_path.resolve()) \
            or lock["splits_sha256"] != sha256(manifest_path) \
            or lock["source_sha256"] != sha256(Path(lock["source"])) \
            or lock["binary_sha256"] != sha256(Path(lock["binary"])) \
            or lock["verifier_sha256"] != sha256(executable("verifier")) \
            or lock["sources_sha256"] != sha256(Path(lock["sources_path"])) \
            or lock["shortlist_sha256"] != sha256(Path(lock["shortlist_path"])) \
            or lock["qualification_sha256"] != sha256(Path(lock["qualification_path"])):
        raise ValueError("invalid finalist freeze")
    marker = lock_path.with_suffix(".opened")
    with marker.open("x", encoding="utf-8") as stream:
        stream.write(sha256(lock_path) + "\n")
    manifest = load_manifest(manifest_path)
    verifier = executable("verifier")
    result = []
    for row in manifest["locked_holdout"]["traces"]:
        trace = ROOT / row["path"]
        if sha256(trace) != row["sha256"]:
            raise ValueError("holdout trace digest mismatch")
        baseline = cells(strict_json(run([str(verifier), "baseline", str(trace)], 120)),
                         {"belady", "lru", "sieve", "s3fifo", "scanguard"})
        candidate = cells(strict_json(run([str(verifier), "eval", "--policy", lock["binary"],
                                           "--trace", str(trace)], 120)), {"candidate"})
        for percent in PERCENTS:
            result.append({"trace": row["source_id"], "percent": percent,
                           "candidate_misses": candidate["candidate", percent]["misses"],
                           "sieve_misses": baseline["sieve", percent]["misses"],
                           "s3fifo_misses": baseline["s3fifo", percent]["misses"]})
    report = {"schema_version": 1, "freeze_sha256": sha256(lock_path), "cells": result}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("qualify", "freeze", "holdout"))
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests/splits.toml")
    parser.add_argument("--shortlist", type=Path, default=ROOT / "manifests/shortlist.toml")
    parser.add_argument("--report", type=Path, default=ROOT / "target/qualification/report.json")
    parser.add_argument("--lock", type=Path, default=ROOT / "target/finalist-freeze.json")
    parser.add_argument("--output", type=Path, default=ROOT / "target/qualification/holdout.json")
    parser.add_argument("--repeats", type=int, default=128)
    args = parser.parse_args()
    if args.command == "qualify":
        result = qualify(args.manifest, args.shortlist, args.report, args.repeats)
        print(json.dumps({"eligible": [item["eligible"] for item in result["candidates"]],
                          "upper_95": [[cell["upper_95"] for cell in item["cells"]]
                                       for item in result["candidates"]]}, sort_keys=True))
    elif args.command == "freeze":
        print(json.dumps(freeze(args.report, args.manifest, args.shortlist, args.lock), sort_keys=True))
    else:
        print(json.dumps(holdout(args.lock, args.manifest, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
