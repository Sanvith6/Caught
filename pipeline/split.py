"""Lineage-isolated corpus manifest and deterministic offline smoke corpus."""

import argparse
import hashlib
import json
import os
import tomllib
from pathlib import Path

from pipeline.synthetic import generate

SPLITS = ("train", "validation", "locked_holdout")
ROOT = Path(__file__).resolve().parent.parent


def sha256(path: Path) -> str:
    hashed = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hashed.update(chunk)
    return hashed.hexdigest()


def make_synthetic(root: Path, requests: int) -> list[Path]:
    families = [
        ("train", "get-skew", "pure-get", 101, {}),
        ("train", "interleaved-scan", "mixed", 211, {}),
        ("train", "correlated-scan", "mixed_correlated_scan", 307, {}),
        ("validation", "cyclic-zipf", "mixed_cyclic_scan", 401, {}),
        ("locked_holdout", "wide-scan", "mixed", 503, {"hot_keys": 900, "warm_keys": 2_000, "scan_keys": 12_000}),
    ]
    sidecars = []
    root.mkdir(parents=True, exist_ok=True)
    for split, family, mode, seed, options in families:
        path = root / f"{family}.bin"
        generate(seed, requests, path, mode=mode, **options)
        sidecar = path.with_suffix(".bin.json")
        sidecar.write_text(json.dumps({
            "schema_version": 1,
            "source_id": family,
            "source_group": f"synthetic/{family}",
            "split": split,
            "format": "synthetic-v1",
            "seed": seed,
            "generator_mode": mode,
            "generator_options": options,
            "source_sha256": sha256(path),
            "normalized_path": str(path.resolve()),
            "normalized_sha256": sha256(path),
            "counts": {"emitted_pages": requests},
        }, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        sidecars.append(sidecar)
    return sidecars


def write_manifest(sidecars: list[Path], output: Path) -> dict:
    grouped: dict[str, list[dict]] = {name: [] for name in SPLITS}
    ownership: dict[str, str] = {}
    digests: dict[str, str] = {}
    source_digests: dict[str, str] = {}
    ids: set[str] = set()
    for path in sidecars:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("schema_version") != 1:
            raise ValueError("unknown sidecar schema")
        split = report["split"]
        group = report["source_group"]
        if split not in SPLITS or not group:
            raise ValueError("invalid split or source group")
        previous = ownership.setdefault(group, split)
        if previous != split:
            raise ValueError(f"source-group overlap: {group}")
        if report["source_id"] in ids:
            raise ValueError("duplicate source id")
        ids.add(report["source_id"])
        raw = report["source_sha256"]
        if raw in source_digests and source_digests[raw] != split:
            raise ValueError("source derivative crosses split boundary")
        source_digests[raw] = split
        normalized = Path(report["normalized_path"]).resolve()
        actual = sha256(normalized)
        if actual != report["normalized_sha256"]:
            raise ValueError("normalized digest mismatch")
        if actual in digests and digests[actual] != split:
            raise ValueError("identical trace bytes cross split boundary")
        digests[actual] = split
        grouped[split].append({
            "source_id": report["source_id"],
            "source_group": group,
            "path": os.path.relpath(normalized, ROOT).replace("\\", "/") if normalized.is_relative_to(ROOT) else str(normalized),
            "sha256": actual,
            "source_sha256": report["source_sha256"],
        })
    if any(not grouped[name] for name in SPLITS):
        raise ValueError("all three splits require at least one group")
    if len({item["source_group"] for rows in grouped.values() for item in rows}) < 5:
        raise ValueError("at least five independent source groups required")
    lines = ["schema_version = 1", "hash = \"sha256\"", ""]
    for split in SPLITS:
        lines.append(f"[{split}]")
        lines.append(f"group_count = {len({row['source_group'] for row in grouped[split]})}")
        for row in sorted(grouped[split], key=lambda item: item["source_id"]):
            lines.append("[[" + split + ".traces]]")
            for key, value in row.items():
                lines.append(f"{key} = {json.dumps(value)}")
        lines.append("")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    parsed = tomllib.loads(output.read_text(encoding="utf-8"))
    for split in SPLITS:
        assert len(parsed[split]["traces"]) == len(grouped[split])
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", choices=("synthetic-multi", "sidecars"), required=True)
    parser.add_argument("--out-root", type=Path, default=Path("target/corpus"))
    parser.add_argument("--manifest", type=Path, default=Path("manifests/splits.toml"))
    parser.add_argument("--requests", type=int, default=30_000)
    parser.add_argument("sidecars", nargs="*", type=Path)
    args = parser.parse_args()
    if args.corpus == "synthetic-multi":
        if args.requests < 1_000 or args.sidecars:
            parser.error("synthetic corpus needs >=1000 requests and no sidecars")
        inputs = make_synthetic(args.out_root, args.requests)
    else:
        inputs = args.sidecars
    parsed = write_manifest(inputs, args.manifest)
    print(json.dumps({name: parsed[name]["group_count"] for name in SPLITS}, sort_keys=True))


if __name__ == "__main__":
    main()
