"""Configuration loading and validation utilities.

Supports layered config: .env → default.yaml → experiment.yaml → CLI overrides.
"""

import os
import yaml
import copy
from pathlib import Path
from typing import Any, Dict, Optional


def _load_dotenv():
    """Load .env file from project root into os.environ (no external deps)."""
    project_root = Path(__file__).parent.parent.parent
    env_path = project_root / ".env"
    if not env_path.exists():
        return

    with open(env_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            # Don't override existing env vars
            if key not in os.environ:
                os.environ[key] = value


def _apply_env_overrides(config: Dict) -> Dict:
    """Apply environment variables as config overrides.

    Mapping:
        GOOGLE_API_KEY   → already read by feedback_engine via os.environ
        GEMINI_MODEL     → config['llm']['model']
        MARLF_DEVICE     → config['project']['device']
        MARLF_SEED       → config['project']['seed']
        MARLF_ENV        → config['environment']['name']
        MARLF_TIMESTEPS  → config['training']['total_timesteps']
        MARLF_LOG_DIR    → config['project']['log_dir']
        MARLF_CHECKPOINT_DIR → config['project']['checkpoint_dir']
        TENSORBOARD_ENABLED  → config['logging']['tensorboard']
        WANDB_ENABLED    → config['logging']['wandb']
        WANDB_PROJECT    → config['logging']['wandb_project']
        WANDB_ENTITY     → config['logging']['wandb_entity']
        DASHBOARD_PORT   → (used by dashboard.py directly)
    """
    env_map = {
        "GEMINI_MODEL":         ("llm", "model"),
        "MARLF_DEVICE":         ("project", "device"),
        "MARLF_LOG_DIR":        ("project", "log_dir"),
        "MARLF_CHECKPOINT_DIR": ("project", "checkpoint_dir"),
        "WANDB_PROJECT":        ("logging", "wandb_project"),
        "WANDB_ENTITY":         ("logging", "wandb_entity"),
    }
    int_map = {
        "MARLF_SEED":       ("project", "seed"),
        "MARLF_TIMESTEPS":  ("training", "total_timesteps"),
    }
    bool_map = {
        "TENSORBOARD_ENABLED": ("logging", "tensorboard"),
        "WANDB_ENABLED":       ("logging", "wandb"),
    }
    env_name_key = "MARLF_ENV"

    for env_key, (section, key) in env_map.items():
        val = os.environ.get(env_key)
        if val:
            config.setdefault(section, {})[key] = val

    for env_key, (section, key) in int_map.items():
        val = os.environ.get(env_key)
        if val:
            config.setdefault(section, {})[key] = int(val)

    for env_key, (section, key) in bool_map.items():
        val = os.environ.get(env_key)
        if val:
            config.setdefault(section, {})[key] = val.lower() in ("true", "1", "yes")

    val = os.environ.get(env_name_key)
    if val:
        config.setdefault("environment", {})["name"] = val

    return config


def deep_merge(base: Dict, override: Dict) -> Dict:
    """Deep merge two dictionaries. Override values take precedence."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(
    config_path: Optional[str] = None,
    experiment_config: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load configuration from YAML files with layered overrides.

    Priority: CLI overrides > experiment_config > .env vars > default.yaml

    Args:
        config_path: Path to base config file. If None, uses config/default.yaml.
        experiment_config: Path to experiment-specific config overlay.
        overrides: Dictionary of runtime overrides (e.g., from CLI).

    Returns:
        Merged configuration dictionary.
    """
    # Auto-load .env file
    _load_dotenv()

    # Find default config
    if config_path is None:
        project_root = Path(__file__).parent.parent.parent
        config_path = project_root / "config" / "default.yaml"

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Apply .env overrides
    config = _apply_env_overrides(config)

    # Apply experiment overlay
    if experiment_config is not None:
        with open(experiment_config, "r") as f:
            exp_config = yaml.safe_load(f)
        config = deep_merge(config, exp_config)

    # Apply runtime overrides (highest priority)
    if overrides:
        config = deep_merge(config, overrides)

    # Resolve device
    if config.get("project", {}).get("device") == "auto":
        import torch
        config["project"]["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    # Resolve paths
    project_root = Path(__file__).parent.parent.parent
    for key in ["log_dir", "checkpoint_dir", "figure_dir"]:
        if key in config.get("project", {}):
            path = Path(config["project"][key])
            if not path.is_absolute():
                config["project"][key] = str(project_root / path)

    return config


def get_nested(config: Dict, key_path: str, default: Any = None) -> Any:
    """Get a nested config value using dot notation.

    Example: get_nested(config, 'training.lr') -> 3e-4
    """
    keys = key_path.split(".")
    value = config
    for key in keys:
        if isinstance(value, dict) and key in value:
            value = value[key]
        else:
            return default
    return value


def validate_config(config: Dict) -> None:
    """Validate configuration values."""
    required_sections = ["training", "network", "environment", "llm", "memory", "reward"]
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required config section: {section}")

    # Validate training params
    t = config["training"]
    assert t["gamma"] > 0 and t["gamma"] <= 1, "gamma must be in (0, 1]"
    assert t["clip_range"] > 0 and t["clip_range"] < 1, "clip_range must be in (0, 1)"
    assert t["lr"] > 0, "Learning rate must be positive"
    assert t["batch_size"] > 0, "Batch size must be positive"

    # Validate reward params
    r = config["reward"]
    assert r["alpha_init"] >= 0, "alpha_init must be non-negative"
    assert r["beta_init"] >= 0, "beta_init must be non-negative"
    assert r["alpha_min"] <= r["alpha_max"], "alpha_min must be <= alpha_max"
    assert r["beta_min"] <= r["beta_max"], "beta_min must be <= beta_max"
        
    # Validate memory params
    m = config["memory"]
    assert m["capacity"] > 0, "Memory capacity must be positive"
    assert 0 < m["decay_rate"] <= 1, "decay_rate must be in (0, 1]"
