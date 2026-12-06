"""caught compile: End-to-end KV-cache policy compiler and regime guardrail."""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _exe(name: str) -> Path:
    suffix = ".exe" if (ROOT / "target/release" / f"{name}.exe").exists() else ""
    return ROOT / "target/release" / f"{name}{suffix}"


def split_kvbin(src: Path, train_out: Path, val_out: Path) -> None:
    """Split a .kvbin trace chronologically 70% Train / 30% Val."""
    data = src.read_bytes()
    if len(data) < 12 or data[:4] != b"CKV1":
        raise ValueError(f"invalid CKV1 file: {src}")
    num_req = struct.unpack_from("<I", data, 4)[0]
    pos = 12
    records: list[bytes] = []
    for _ in range(num_req):
        n = struct.unpack_from("<I", data, pos + 16)[0]
        end = pos + 20 + n * 8
        records.append(data[pos:end])
        pos = end
    cut = int(num_req * 0.7)
    for out, part in ((train_out, records[:cut]), (val_out, records[cut:])):
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as f:
            f.write(struct.pack("<4sII", b"CKV1", len(part), 0))
            for rec in part:
                f.write(rec)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile optimal KV-cache policy for a trace.")
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--capacity", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    train_kv = args.out / "splits/train.kvbin"
    val_kv = args.out / "splits/val.kvbin"
    split_kvbin(args.trace, train_kv, val_kv)

    builder, verifier = _exe("policy-build"), _exe("verifier")
    base_val = json.loads(subprocess.check_output([str(verifier), "kv-baseline", str(val_kv)], text=True))
    val_map = {(c["policy"], c["percent"]): c for c in base_val["cells"]}
    lru_saved = val_map["vllm_lru", args.capacity]["prefill_cost_saved_pct"]
    s3_saved = val_map["s3fifo", args.capacity]["prefill_cost_saved_pct"]

    candidates = [ROOT / "policies/seed_kv.rs", ROOT / "policies/finalist_kv.rs"]
    best: dict | None = None
    suffix = ".dll" if (ROOT / "target/release/verifier.exe").exists() else ".so"

    for cand_rs in candidates:
        if not cand_rs.exists():
            continue
        lib = args.out / f"tmp_{cand_rs.stem}{suffix}"
        subprocess.run([str(builder), "--source", str(cand_rs), "--out", str(lib)], check=True, stdout=subprocess.DEVNULL)
        ev = json.loads(subprocess.check_output([str(verifier), "kv-eval", str(lib), str(val_kv), str(args.capacity)], text=True))
        cell = ev["cells"][0]
        if cell["hot_path_allocations"] != 0:
            lib.unlink(missing_ok=True)
            continue
        if best is None or cell["prefill_cost_saved_pct"] > best["val_saved_pct"]:
            best = {
                "source": cand_rs,
                "lib": lib,
                "val_saved_pct": cell["prefill_cost_saved_pct"],
                "hot_path_allocations": cell["hot_path_allocations"],
            }
        else:
            lib.unlink(missing_ok=True)

    if best is None or best["val_saved_pct"] <= lru_saved:
        if best is not None:
            best["lib"].unlink(missing_ok=True)
        report = {
            "status": "guardrail_triggered",
            "recommendation": "vllm_lru",
            "capacity_pct": args.capacity,
            "vllm_lru_saved_pct": lru_saved,
            "s3fifo_saved_pct": s3_saved,
            "best_candidate_saved_pct": best["val_saved_pct"] if best else None,
        }
        (args.out / "compile_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    final_lib = args.out / f"policy{suffix}"
    shutil.move(str(best["lib"]), str(final_lib))
    shutil.copy2(str(best["source"]), str(args.out / "policy.rs"))
    bench = json.loads(subprocess.check_output([str(verifier), "kv-bench", str(final_lib), str(val_kv), str(args.capacity), "20"], text=True))

    report = {
        "status": "compiled",
        "recommendation": "caught_kv",
        "policy_source": str(best["source"].name),
        "capacity_pct": args.capacity,
        "val_prefill_cost_saved_pct": best["val_saved_pct"],
        "vllm_lru_saved_pct": lru_saved,
        "s3fifo_saved_pct": s3_saved,
        "gain_vs_vllm_lru_pct": round((best["val_saved_pct"] - lru_saved) / max(lru_saved, 1e-9) * 100.0, 2),
        "gain_vs_s3fifo_pct": round((best["val_saved_pct"] - s3_saved) / max(s3_saved, 1e-9) * 100.0, 2),
        "cpu_ratio_vs_lru": bench["ratio_vs_lru"],
        "cpu_ratio_vs_s3fifo": bench["ratio_vs_s3fifo"],
        "cand_ns_per_block": bench["cand_ns_per_block"],
        "hot_path_allocations": best["hot_path_allocations"],
    }
    (args.out / "compile_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
