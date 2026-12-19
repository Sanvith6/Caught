"""Thin wrapper for `caught_vllm.bench`."""

from __future__ import annotations

from pathlib import Path
import sys

PY_SRC = Path(__file__).resolve().parents[1] / "crates" / "caught-kv-pyo3" / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from caught_vllm.bench import main  # noqa: E402

if __name__ == "__main__":
    main()
