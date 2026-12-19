## Summary
<!-- Concise description of what changed and why. -->

## PR Checklist
- [ ] Rust unit & fuzz tests pass (`cargo test --manifest-path crates/caught-kv-pyo3/Cargo.toml --no-default-features`)
- [ ] Red-Team suite passes (`python -m unittest discover -s tests -p "test_sprint5_5_redteam.py" -v`)
- [ ] Fail-Closed tests pass (`python -m unittest discover -s tests -p "test_sprint6_fail_closed.py" -v`)
- [ ] Observability & zero-PII tests pass (`python -m unittest discover -s tests -p "test_sprint7_observability.py" -v`)
- [ ] `caught-check` exits `0` with `shadowing_sos: []`
- [ ] Zero tracked `*.so`, `*.whl`, `*.pyc`, `artifacts/`, `dist/`, `local_disclosure/`, or hardcoded personal paths
