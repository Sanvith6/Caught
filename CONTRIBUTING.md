# Contributing to Caught-Oblivious

Thank you for contributing to Caught-Oblivious. Please review [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md) before submitting a change.

## Local Development Setup

Use a clean Python virtual environment so no stale in-tree `*.so` binary shadows the installed wheel:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "maturin>=1.16,<2.0" "prometheus-client>=0.20.0"

# Build & install the native Rust + PyO3 plugin cleanly
cd crates/caught-kv-pyo3
maturin build --release
pip install --force-reinstall --no-deps target/wheels/caught_kv_pyo3-*.whl
cd ../..

# Verify install, vLLM hooks (if vllm is installed), and zero .so shadowing
CAUGHT_CONFIG=caught.yaml.example caught-check
```

Do not copy compiled `*.so`, `*.pyd`, or `*.dll` files into `crates/caught-kv-pyo3/python/`.

## Running Tests

```bash
# Rust core unit & fuzz tests (8/8)
cargo test --manifest-path crates/caught-kv-pyo3/Cargo.toml --no-default-features

# Python Red-Team, Fail-Closed & Observability suites (15/15)
python -m unittest discover -s tests -p "test_sprint5_5_redteam.py" -v
python -m unittest discover -s tests -p "test_sprint6_fail_closed.py" -v
python -m unittest discover -s tests -p "test_sprint7_observability.py" -v

# Reproducible CPU audit report
caught-bench --suite cpu --config caught.yaml.example
```

## Pull Request Rules

- **Security & Zero-PII:** Never log, export, or assert on raw prompt text, token contents, or unhashed tenant identifiers. Prefix all Prometheus metrics with `caught_oblivious_`.
- **Fail-Closed Boundary:** All hooks into `vLLM` internals must degrade cleanly to stock LRU on exception or attribute drift without dropping requests.
- **No Unwanted Artifacts:** Do not commit `*.so`, `*.whl`, `*.pyc`, `target/`, `artifacts/`, `dist/`, `local_disclosure/`, or hardcoded personal filesystem paths.
- **Security Issues:** Report vulnerabilities privately per [SECURITY.md](SECURITY.md), never in public issues or PRs.
