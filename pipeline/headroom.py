"""Exact MIN headroom on Train and Validation only (5% cache)."""

import argparse
import json
import tomllib
from pathlib import Path

from pipeline.evaluator import ROOT, executable, run, sha256, strict_json


def report(manifest_path: Path) -> list[dict]:
    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("invalid manifest")
    rows = manifest["train"]["traces"] + manifest["validation"]["traces"]
    cache = ROOT / "target/headroom"
    cache.mkdir(parents=True, exist_ok=True)
    verifier = executable("verifier")
    results = []
    for row in rows:
        trace = ROOT / row["path"]
        if sha256(trace) != row["sha256"]:
            raise ValueError("trace checksum mismatch")
        cache_file = cache / (row["sha256"] + "-" + sha256(verifier) + "-p5.json")
        if cache_file.exists():
            raw = cache_file.read_text(encoding="utf-8")
        else:
            raw = run([str(verifier), "baseline", str(trace), "--percent", "5"], 900)
            cache_file.write_text(raw, encoding="utf-8")
        data = strict_json(raw)
        found = {cell["policy"]: cell for cell in data["cells"]}
        if set(found) != {"belady", "lru", "sieve", "s3fifo", "scanguard"} \
                or len(data["cells"]) != 5 or any(cell["percent"] != 5 for cell in data["cells"]):
            raise ValueError("incomplete headroom report")
        requests = found["belady"]["requests"]
        minimum = found["belady"]["misses"]
        stronger = min(found["sieve"]["misses"], found["s3fifo"]["misses"])
        if minimum > stronger:
            raise ValueError("MIN exceeds baseline")
        results.append({"trace": row["source_id"], "split": "train" if row in manifest["train"]["traces"] else "validation",
                        "requests": requests, "unique_pages": data["unique_pages"],
                        "min": minimum, "sieve": found["sieve"]["misses"],
                        "s3fifo": found["s3fifo"]["misses"],
                        "headroom_vs_stronger_baseline": (stronger - minimum) / stronger})
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests/splits.toml")
    parser.add_argument("--output", type=Path, default=ROOT / "target/headroom/report.json")
    args = parser.parse_args()
    rows = report(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"schema_version": 1, "capacity_percent": 5, "rows": rows},
                                      sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print("Trace | Requests | Unique Pages | MIN | SIEVE | S3-FIFO | Headroom")
    for row in rows:
        print(f"{row['trace']} | {row['requests']} | {row['unique_pages']} | {row['min']} | "
              f"{row['sieve']} | {row['s3fifo']} | {row['headroom_vs_stronger_baseline']:.2%}")


if __name__ == "__main__":
    main()
