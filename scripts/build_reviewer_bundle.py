"""Builds the confidential Mozilla reviewer bundle `dist/caught-oblivious-v1.0.0-reviewer-bundle.tar.gz`."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

REVIEWER_GUIDE = """# Caught-Oblivious v1.0.0 — Reviewer Verification Guide

This archive contains the clean `Caught-Oblivious` `v1.0.0` source tree, Apache-2.0 `LICENSE`, threat model (`docs/THREAT_MODEL.md`), security policy (`SECURITY.md`), and live RTX 3050 evidence artifacts (`artifacts/repro_sprint7c/`).

## 2-Minute CPU Verification

```bash
# 1. Rust core unit & fuzz tests (8/8 PASS)
cargo test --manifest-path crates/caught-kv-pyo3/Cargo.toml --no-default-features

# 2. Build & install the native PyO3 plugin wheel into your Python >=3.10 venv
cd crates/caught-kv-pyo3
maturin build --release
pip install --force-reinstall --no-deps target/wheels/caught_kv_pyo3-*.whl
cd ../..

# 3. Verify clean install & zero .so shadowing
CAUGHT_CONFIG=caught.yaml.example caught-check

# 4. Run CPU Red-Team, Fail-Closed & Observability suites (15 tests total)
python -m unittest discover -s tests -p "test_sprint5_5_redteam.py" -v
python -m unittest discover -s tests -p "test_sprint6_fail_closed.py" -v
python -m unittest discover -s tests -p "test_sprint7_observability.py" -v

# 5. Run reproducible CPU audit bundle
caught-bench --suite cpu --config caught.yaml.example

# 6. Inspect the saved Sprint 7c live RTX 3050 telemetry snapshot
caught-top --source artifacts/repro_sprint7c/telemetry_snapshot.json --once
```

## Optional Live GPU Verification (Requires CUDA + `vllm==0.19.0`)

```bash
VLLM_PLUGINS=caught_kv caught-bench --suite live-gpu --config caught.yaml.example
```

Expected key metrics (`v1.0.0`, `artifacts/repro_sprint7c/report.json`):
- **Test 4A (32 concurrent batch reqs):** `32/32` bit-exact, `0` crashes, conservation `256` blocks (`delta_sync_4a=43`, `delta_emerg_4a=43` at `205/256` peak in-flight active blocks).
- **Test 4B (Loaded 6-tenant attack):** Stock vLLM (`R2_all=0.995`, `GT_R2_post=1.000`, `5-Cls%=100.0%`, `honest_hit%=0.00%`) vs. Caught-Oblivious (`R2_all=0.076`, `R2_post=0.057`, `GT_R2_post=0.000`, `MI_mm=0.085`, `5-Cls%=23.3%`, `honest_hit%=27.40%`, `locked=1`, `honest_false_locks=0/4`, `delta_sync_4b=0`, `delta_emerg_4b=0`).
"""

_FORBIDDEN_SUBSTRINGS = (".so", ".whl", ".pyc", ".venv", "local_disclosure/", "target/wheels")


def build_bundle(repo_root: Path | None = None) -> Path:
    root = repo_root or Path(__file__).resolve().parents[1]
    dist_dir = root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    out_tar = dist_dir / "caught-oblivious-v1.0.0-reviewer-bundle.tar.gz"

    tree_ref = subprocess.check_output(["git", "write-tree"], cwd=root, text=True).strip()
    git_tar_bytes = subprocess.check_output(
        ["git", "archive", "--format=tar", "--prefix=caught-oblivious-v1.0.0/", tree_ref],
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
            gz.add(p, arcname=f"caught-oblivious-v1.0.0/artifacts/repro_sprint7c/{name}")

        guide_bytes = REVIEWER_GUIDE.encode("utf-8")
        info = tarfile.TarInfo(name="caught-oblivious-v1.0.0/REVIEWER_GUIDE.md")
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
