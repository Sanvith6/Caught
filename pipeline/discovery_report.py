"""Read-only Train and Validation report for an evolved policy; never opens Holdout."""

import argparse
import json
import os
import tomllib
from pathlib import Path

from pipeline.evaluator import ROOT, cells, evaluate, executable, run, sha256, strict_json


def report(source: Path, manifest_path: Path) -> dict:
    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("hash") != "sha256":
        raise ValueError("invalid manifest")
    os.environ["CAUGHT_SPLITS_MANIFEST"] = str(manifest_path.resolve())
    train_metrics = evaluate(str(source))
    if "error" in train_metrics:
        raise ValueError("policy failed safe Train evaluation")
    suffix = ".dll" if os.name == "nt" else ".so"
    library = ROOT / "target/evolve" / (sha256(source) + suffix)
    if not library.exists():
        run([str(executable("policy-build")), "--source", str(source.resolve()), "--out", str(library)], 10)
    verifier = executable("verifier")
    rows = []
    validation_eligible = True
    for split in ("train", "validation"):
        for entry in manifest[split]["traces"]:
            trace = ROOT / entry["path"]
            if sha256(trace) != entry["sha256"]:
                raise ValueError("trace digest mismatch")
            baseline = cells(strict_json(run([str(verifier), "baseline", str(trace)], 900)),
                             {"belady", "lru", "sieve", "s3fifo", "scanguard"})
            candidate = cells(strict_json(run([str(verifier), "eval", "--policy", str(library),
                                               "--trace", str(trace)], 120)), {"candidate"})
            for percent in (1, 5, 15):
                c = candidate["candidate", percent]["misses"]
                s = baseline["sieve", percent]["misses"]
                f = baseline["s3fifo", percent]["misses"]
                passed = 100 * c <= 102 * min(s, f)
                if split == "validation" and not passed:
                    validation_eligible = False
                rows.append({"split": split, "trace": entry["source_id"], "percent": percent,
                             "requests": candidate["candidate", percent]["requests"],
                             "candidate_misses": c, "sieve_misses": s, "s3fifo_misses": f,
                             "gain_vs_sieve": 1 - c / s if s else 0.0,
                             "gain_vs_s3fifo": 1 - c / f if f else 0.0,
                             "passes_2pct_gate": passed})
    return {"schema_version": 1, "source_sha256": sha256(source),
            "binary_sha256": sha256(library), "manifest_sha256": sha256(manifest_path),
            "train_metrics": train_metrics, "validation_eligible": validation_eligible,
            "promotion_eligible": bool(train_metrics["eligible_for_promotion"] and validation_eligible),
            "cells": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests/inner-loop.toml")
    parser.add_argument("--output", type=Path, default=ROOT / "target/evolve/discovery-report.json")
    args = parser.parse_args()
    result = report(args.policy, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"promotion_eligible": result["promotion_eligible"],
                      "validation_eligible": result["validation_eligible"],
                      "train_score": result["train_metrics"]["combined_score"]}, sort_keys=True))


if __name__ == "__main__":
    main()
