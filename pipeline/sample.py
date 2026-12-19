"""Deterministic temporal-window Train sample for the fast evolution loop."""

import argparse
import json
import tomllib
from pathlib import Path

from pipeline.evaluator import ROOT, sha256

RECORD_BYTES = 21


def sample(source: Path, output: Path, per_window: int) -> None:
    if source.stat().st_size % RECORD_BYTES:
        raise ValueError("truncated source trace")
    total = source.stat().st_size // RECORD_BYTES
    if total < 3 * per_window:
        raise ValueError("source too short for three windows")
    starts = [total // 10, total // 2, total * 9 // 10 - per_window]
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as raw, output.open("wb") as target:
        for start in starts:
            raw.seek(start * RECORD_BYTES)
            remaining = per_window * RECORD_BYTES
            while remaining:
                block = raw.read(min(1 << 20, remaining))
                if not block:
                    raise ValueError("short source trace")
                target.write(block)
                remaining -= len(block)


def make_manifest(source: Path, output: Path, per_window: int) -> None:
    full = tomllib.loads(source.read_text(encoding="utf-8"))
    if full.get("schema_version") != 1 or full.get("hash") != "sha256":
        raise ValueError("invalid full manifest")
    lines = ["schema_version = 1", 'hash = "sha256"',
             'purpose = "Train temporal-window samples; Validation and Holdout remain full and isolated"', ""]
    for split in ("train", "validation", "locked_holdout"):
        lines.append(f"[{split}]")
        lines.append(f"group_count = {full[split]['group_count']}")
        for row in full[split]["traces"]:
            item = dict(row)
            if split == "train":
                trace = ROOT / row["path"]
                if sha256(trace) != row["sha256"]:
                    raise ValueError("full trace digest mismatch")
                path = ROOT / "target/corpus/real-train-samples" / (row["source_id"] + ".bin")
                sample(trace, path, per_window)
                item["path"] = path.relative_to(ROOT).as_posix()
                item["sha256"] = sha256(path)
            lines.append(f"[[{split}.traces]]")
            for key, value in item.items():
                lines.append(f"{key} = {json.dumps(value)}")
        lines.append("")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "manifests/splits.toml")
    parser.add_argument("--output", type=Path, default=ROOT / "manifests/inner-loop.toml")
    parser.add_argument("--per-window", type=int, default=100_000)
    args = parser.parse_args()
    if args.per_window < 1_000:
        parser.error("per-window must be at least 1000")
    make_manifest(args.source, args.output, args.per_window)
    print(json.dumps({"manifest": str(args.output), "train_windows_per_trace": 3,
                      "requests_per_window": args.per_window}))


if __name__ == "__main__":
    main()
