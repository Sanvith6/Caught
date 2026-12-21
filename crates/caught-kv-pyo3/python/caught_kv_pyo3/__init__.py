from importlib.metadata import PackageNotFoundError, version as _pkg_version

from .caught_kv_pyo3 import NativeCaughtQueue, RustTraitPolicy

try:
    __version__ = _pkg_version("caught-kv-pyo3")
except PackageNotFoundError:
    __version__ = "2.0.0a1"

__all__ = ["NativeCaughtQueue", "RustTraitPolicy", "__version__"]
