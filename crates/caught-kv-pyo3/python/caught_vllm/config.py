"""Declarative configuration loader for Caught-Oblivious (`caught.yaml` + env precedence)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class CaughtConfigError(ValueError):
    """Raised when `caught.yaml` or `CAUGHT_*` environment configuration is invalid."""


@dataclass(frozen=True)
class DpConfig:
    epsilon: float = 0.50
    delta: float = 1e-5
    epoch_ms: float = 550.0
    min_lease_blocks: int = 48


@dataclass(frozen=True)
class SentinelConfig:
    min_track1_reprobes: int = 6
    mirror_pair_threshold: int = 4


@dataclass(frozen=True)
class SafetyConfig:
    fail_closed_fallback: bool = True
    zero_pii_telemetry: bool = True


@dataclass(frozen=True)
class TelemetryConfig:
    snapshot_path: str | None = None


@dataclass(frozen=True)
class CaughtConfig:
    mode: str = "oblivious"
    dp: DpConfig = field(default_factory=DpConfig)
    sentinel: SentinelConfig = field(default_factory=SentinelConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    sources: dict[str, str] = field(default_factory=dict)


_ALLOWED_TOP_KEYS = {"mode", "dp", "sentinel", "safety", "telemetry"}
_ALLOWED_DP_KEYS = {"epsilon", "delta", "epoch_ms", "min_lease_blocks"}
_ALLOWED_SENTINEL_KEYS = {"min_track1_reprobes", "mirror_pair_threshold"}
_ALLOWED_SAFETY_KEYS = {"fail_closed_fallback", "zero_pii_telemetry"}
_ALLOWED_TELEMETRY_KEYS = {"snapshot_path"}
_ALLOWED_MODES = {
    "oblivious",
    "disabled",
    "off",
    "stock_vllm",
    "strict_lease",
    "elastic_no_dp",
    "dp_lease",
    "shield",
}


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val:
        return ""
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    try:
        if "." in val or "e" in low:
            return float(val)
        return int(val)
    except ValueError:
        return val


def _minimal_yaml_load(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    current_section: dict[str, Any] | None = None
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        # Strip inline comments outside quotes
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        if ":" not in line:
            raise CaughtConfigError(f"Malformed YAML at line {lineno}: missing ':'")
        key, rest = line.strip().split(":", 1)
        key = key.strip()
        rest = rest.strip()
        if indent == 0:
            if not rest:
                sec: dict[str, Any] = {}
                root[key] = sec
                current_section = sec
            else:
                root[key] = _parse_scalar(rest)
                current_section = None
        else:
            if current_section is None:
                raise CaughtConfigError(f"Unexpected indentation at line {lineno}")
            current_section[key] = _parse_scalar(rest)
    return root


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CaughtConfigError(f"Failed to read config file {path}: {exc}") from exc
    try:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(text)
    except ImportError:
        data = _minimal_yaml_load(text)
    except Exception as exc:
        raise CaughtConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise CaughtConfigError(f"Top-level YAML in {path} must be a mapping")
    return data


def _parse_bool(val: Any, name: str) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    raise CaughtConfigError(f"Invalid boolean for {name}: {val!r}")


def _validate_section(data: dict[str, Any], allowed: set[str], prefix: str) -> None:
    unknown = set(data.keys()) - allowed
    if unknown:
        raise CaughtConfigError(f"Unknown config keys in {prefix}: {sorted(unknown)}")


def load_config(config_path: str | Path | None = None) -> CaughtConfig:
    """Load and validate Caught config with precedence: CAUGHT_* env > CAUGHT_CONFIG > defaults."""
    sources: dict[str, str] = {
        "mode": "default",
        "dp.epsilon": "default",
        "dp.delta": "default",
        "dp.epoch_ms": "default",
        "dp.min_lease_blocks": "default",
        "sentinel.min_track1_reprobes": "default",
        "sentinel.mirror_pair_threshold": "default",
        "safety.fail_closed_fallback": "default",
        "safety.zero_pii_telemetry": "default",
        "telemetry.snapshot_path": "default",
    }

    yaml_data: dict[str, Any] = {}
    cfg_env = os.environ.get("CAUGHT_CONFIG")
    resolved_path: Path | None = None
    if config_path is not None:
        resolved_path = Path(config_path)
        if not resolved_path.exists():
            raise CaughtConfigError(f"Config file not found: {resolved_path}")
    elif cfg_env:
        resolved_path = Path(cfg_env)
        if not resolved_path.exists():
            raise CaughtConfigError(f"CAUGHT_CONFIG file not found: {resolved_path}")
    elif Path("caught.yaml").exists():
        resolved_path = Path("caught.yaml")

    if resolved_path is not None:
        yaml_data = _load_yaml_dict(resolved_path)
        _validate_section(yaml_data, _ALLOWED_TOP_KEYS, "root")

    def _pick(section: str | None, key: str, default: Any, env_keys: tuple[str, ...]) -> tuple[Any, str]:
        for ek in env_keys:
            if ek in os.environ and os.environ[ek].strip() != "":
                return os.environ[ek].strip(), "env"
        if section is None:
            if key in yaml_data:
                return yaml_data[key], "yaml"
        else:
            sec_obj = yaml_data.get(section)
            if sec_obj is not None:
                if not isinstance(sec_obj, dict):
                    raise CaughtConfigError(f"Section '{section}' must be a mapping")
                allowed = {
                    "dp": _ALLOWED_DP_KEYS,
                    "sentinel": _ALLOWED_SENTINEL_KEYS,
                    "safety": _ALLOWED_SAFETY_KEYS,
                    "telemetry": _ALLOWED_TELEMETRY_KEYS,
                }[section]
                _validate_section(sec_obj, allowed, section)
                if key in sec_obj:
                    return sec_obj[key], "yaml"
        return default, "default"

    raw_mode, sources["mode"] = _pick(None, "mode", "disabled", ("CAUGHT_MODE",))
    if sources["mode"] == "default" and os.environ.get("CAUGHT_POLICY") == "1":
        raw_mode, sources["mode"] = "shield", "env"
    mode = str(raw_mode).strip().lower()
    if mode not in _ALLOWED_MODES:
        raise CaughtConfigError(f"Invalid mode {mode!r}; expected one of {sorted(_ALLOWED_MODES)}")

    raw_eps, sources["dp.epsilon"] = _pick("dp", "epsilon", 0.50, ("CAUGHT_DP_EPSILON",))
    raw_delta, sources["dp.delta"] = _pick("dp", "delta", 1e-5, ("CAUGHT_DP_DELTA",))
    raw_epoch, sources["dp.epoch_ms"] = _pick("dp", "epoch_ms", 550.0, ("CAUGHT_DP_EPOCH_MS",))
    raw_min_l, sources["dp.min_lease_blocks"] = _pick(
        "dp", "min_lease_blocks", 48, ("CAUGHT_MIN_LEASE_BLOCKS", "CAUGHT_KV_MIN")
    )

    try:
        epsilon = float(raw_eps)
        delta = float(raw_delta)
        epoch_ms = float(raw_epoch)
        min_lease_blocks = int(raw_min_l)
    except (TypeError, ValueError) as exc:
        raise CaughtConfigError(f"Invalid numeric value in dp config: {exc}") from exc

    if epsilon <= 0.0:
        raise CaughtConfigError(f"dp.epsilon must be > 0, got {epsilon}")
    if delta < 0.0 or delta >= 1.0:
        raise CaughtConfigError(f"dp.delta must be in [0, 1), got {delta}")
    if epoch_ms <= 0.0:
        raise CaughtConfigError(f"dp.epoch_ms must be > 0, got {epoch_ms}")
    if min_lease_blocks < 1:
        raise CaughtConfigError(f"dp.min_lease_blocks must be >= 1, got {min_lease_blocks}")

    raw_t1, sources["sentinel.min_track1_reprobes"] = _pick(
        "sentinel", "min_track1_reprobes", 6, ("CAUGHT_SENTINEL_MIN_TRACK1_REPROBES",)
    )
    raw_mp, sources["sentinel.mirror_pair_threshold"] = _pick(
        "sentinel", "mirror_pair_threshold", 4, ("CAUGHT_SENTINEL_MIRROR_PAIR_THRESHOLD",)
    )
    try:
        min_track1_reprobes = int(raw_t1)
        mirror_pair_threshold = int(raw_mp)
    except (TypeError, ValueError) as exc:
        raise CaughtConfigError(f"Invalid integer value in sentinel config: {exc}") from exc

    if min_track1_reprobes < 6:
        raise CaughtConfigError(
            f"sentinel.min_track1_reprobes must be >= 6 (false-lock safety), got {min_track1_reprobes}"
        )
    if mirror_pair_threshold < 1:
        raise CaughtConfigError(f"sentinel.mirror_pair_threshold must be >= 1, got {mirror_pair_threshold}")

    raw_fc, sources["safety.fail_closed_fallback"] = _pick(
        "safety", "fail_closed_fallback", True, ("CAUGHT_FAIL_CLOSED_FALLBACK",)
    )
    raw_pii, sources["safety.zero_pii_telemetry"] = _pick(
        "safety", "zero_pii_telemetry", True, ("CAUGHT_ZERO_PII_TELEMETRY",)
    )
    fail_closed_fallback = _parse_bool(raw_fc, "safety.fail_closed_fallback")
    zero_pii_telemetry = _parse_bool(raw_pii, "safety.zero_pii_telemetry")

    raw_snap, sources["telemetry.snapshot_path"] = _pick(
        "telemetry", "snapshot_path", None, ("CAUGHT_TELEMETRY_PATH",)
    )
    snapshot_path = str(raw_snap).strip() if raw_snap not in (None, "") else None

    return CaughtConfig(
        mode=mode,
        dp=DpConfig(
            epsilon=epsilon,
            delta=delta,
            epoch_ms=epoch_ms,
            min_lease_blocks=min_lease_blocks,
        ),
        sentinel=SentinelConfig(
            min_track1_reprobes=min_track1_reprobes,
            mirror_pair_threshold=mirror_pair_threshold,
        ),
        safety=SafetyConfig(
            fail_closed_fallback=fail_closed_fallback,
            zero_pii_telemetry=zero_pii_telemetry,
        ),
        telemetry=TelemetryConfig(snapshot_path=snapshot_path),
        sources=sources,
    )
