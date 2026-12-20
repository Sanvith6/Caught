"""Builds the confidential reviewer bundle `dist/caught-oblivious-v1.1.0-reviewer-bundle.tar.gz`."""

from __future__ import annotations

import io
import subprocess
import tarfile
from pathlib import Path

REVIEWER_GUIDE = """# Caught-Oblivious v1.1.0 — Reviewer Verification Guide

This archive contains the clean `Caught-Oblivious` `v1.1.0` source tree, Apache-2.0 `LICENSE`, threat model (`docs/THREAT_MODEL.md`), security policy (`SECURITY.md`), gateway references (`docs/gateway/`), live NVIDIA L4 7B evidence (`docs/benchmarks/repro_l4_7b/`), and live RTX 3050 evidence (`artifacts/repro_sprint7c/`).

## 2-Minute CPU Verification

```bash
# 1. Rust core unit & fuzz tests (8/8 PASS)
cargo test --manifest-path crates/caught-kv-pyo3/Cargo.toml --no-default-features

# 2. Build & install the cp310-abi3 PyO3 wheel into your Python >=3.10 venv
cd crates/caught-kv-pyo3
maturin build --release
pip install --force-reinstall --no-deps target/wheels/caught_kv_pyo3-*.whl
cd ../..

# 3. Verify clean install, abi3 wheel, adapter & zero .so shadowing
CAUGHT_CONFIG=caught.yaml.example caught-check

# 4. Run all 6 Python suites (Red-Team, Fail-Closed, Observability, Compat, Scaling, Surface Audit)
python -m unittest discover -s tests -p "test_sprint*.py" -v

# 5. Run reproducible CPU audit bundle
caught-bench --suite cpu --config caught.yaml.example

# 6. Inspect saved live GPU telemetry snapshots
caught-top --source artifacts/repro_sprint7c/telemetry_snapshot.json --once
caught-top --source docs/benchmarks/repro_l4_7b/telemetry_snapshot.json --once
```

## Optional Live GPU Verification (Requires CUDA + `vllm==0.19.0`)

```bash
VLLM_PLUGINS=caught_kv caught-bench --suite live-gpu --profile rtx3050-4gb --config caught.yaml.example
VLLM_PLUGINS=caught_kv caught-bench --suite live-gpu --profile l4-7b --config caught.yaml.example
```
"""

_FORBIDDEN_SUBSTRINGS = (".so", ".whl", ".pyc", ".venv", "local_disclosure/", "target/wheels")


def build_bundle(repo_root: Path | None = None) -> Path:
    root = repo_root or Path(__file__).resolve().parents[1]
    dist_dir = root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    out_tar = dist_dir / "caught-oblivious-v1.1.0-reviewer-bundle.tar.gz"

    tree_ref = subprocess.check_output(["git", "write-tree"], cwd=root, text=True).strip()
    git_tar_bytes = subprocess.check_output(
        ["git", "archive", "--format=tar", "--prefix=caught-oblivious-v1.1.0/", tree_ref],
        cwd=root,
    )

    with tarfile.open(out_tar, "w:gz") as gz:
        with tarfile.open(fileobj=io.BytesIO(git_tar_bytes), mode="r:") as src_tar:
            for member in src_tar.getmembers():
                if any(bad in member.name for bad in _FORBIDDEN_SUBSTRINGS):
                    raise RuntimeError(f"Refusing forbidden artifact in git tree: {member.name}")
                fobj = src_tar.extractfile(member) if member.isfile() else None
                gz.addfile(member, fobj)

        art_dir = root / "artifacts" / "repro_sprint7c"
        for name in ("report.md", "report.json", "telemetry_snapshot.json"):
            p = art_dir / name
            if not p.exists():
                raise FileNotFoundError(f"Missing required Sprint 7c artifact: {p}")
            gz.add(p, arcname=f"caught-oblivious-v1.1.0/artifacts/repro_sprint7c/{name}")

        guide_bytes = REVIEWER_GUIDE.encode("utf-8")
        info = tarfile.TarInfo(name="caught-oblivious-v1.1.0/REVIEWER_GUIDE.md")
        info.size = len(guide_bytes)
        info.mode = 0o644
        gz.addfile(info, io.BytesIO(guide_bytes))

    return out_tar


def main() -> None:
    out_tar = build_bundle()
    size_kb = out_tar.stat().st_size / 1024.0
    print(f"[reviewer-bundle] Built {out_tar} ({size_kb:.1f} KiB)", flush=True)


if __name__ == "__main__":
    main()
