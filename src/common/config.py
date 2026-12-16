"""Configuration loading and path resolution for the submission pipeline."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration using the standard precedence order:

    1. Explicit ``path`` argument (e.g., from ``--config``).
    2. ``$ZIKA_CONFIG`` environment variable (if set and non-empty).
    3. ``REPO_ROOT / "config/paths.yaml"`` (if it exists).
    4. ``REPO_ROOT / "config/paths.example.yaml"`` (fallback template).
    """
    candidates: list[Path] = []
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Configuration file not found: {p}")
        candidates.append(p)
    else:
        env_path = os.environ.get("ZIKA_CONFIG", "").strip()
        if env_path:
            p = Path(env_path)
            if not p.is_file():
                raise FileNotFoundError(f"ZIKA_CONFIG points to missing file: {p}")
            candidates.append(p)
        else:
            local_cfg = REPO_ROOT / "config" / "paths.yaml"
            example_cfg = REPO_ROOT / "config" / "paths.example.yaml"
            if local_cfg.is_file():
                candidates.append(local_cfg)
            elif example_cfg.is_file():
                candidates.append(example_cfg)
            else:
                raise FileNotFoundError(
                    f"No config file found at {local_cfg} or {example_cfg}"
                )

    cfg_path = candidates[0]
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(data).__name__}")
    return data


def resolve_path(cfg: dict[str, Any], *keys: str, default: str | None = None) -> Path:
    """Walk nested keys in ``cfg`` and resolve relative paths against ``REPO_ROOT``."""
    cur: Any = cfg
    for key in keys:
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            cur = None
            break

    raw = cur if cur is not None else default
    if raw is None:
        joined = ".".join(keys)
        raise KeyError(f"Missing configuration key '{joined}' and no default provided")

    p = Path(os.path.expandvars(os.path.expanduser(str(raw))))
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p
