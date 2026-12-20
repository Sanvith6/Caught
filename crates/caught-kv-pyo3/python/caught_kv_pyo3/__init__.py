from importlib.metadata import PackageNotFoundError, version as _pkg_version

from .caught_kv_pyo3 import NativeCaughtQueue

try:
    __version__ = _pkg_version("caught-kv-pyo3")
except PackageNotFoundError:
    __version__ = "1.1.0rc1"

__all__ = ["NativeCaughtQueue", "__version__"]
