"""
Configuration loader with YAML parsing and environment variable resolution.

Handles loading configs from files, environment variable interpolation,
and resolved config generation for reproducibility.
"""

import hashlib
import os
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

from engine.config.schema import Config


class ConfigLoader:
    """Load and resolve configuration from YAML files."""

    ENV_VAR_PATTERN = re.compile(r"\$\{([^}]+)\}")

    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        """Initialize loader with optional config path.

        Args:
            config_path: Path to YAML configuration file
        """
        self.config_path = Path(config_path) if config_path else None
        self._raw_config: Dict[str, Any] = {}
        self._resolved_config: Optional[Config] = None

    def load(self) -> Config:
        """Load and validate configuration from file.

        Returns:
            Validated Config object

        Raises:
            FileNotFoundError: If config file doesn't exist
            ValueError: If config validation fails
        """
        if self.config_path and self.config_path.exists():
            with open(self.config_path) as f:
                self._raw_config = yaml.safe_load(f) or {}
        else:
            self._raw_config = {}

        # Resolve environment variables
        resolved_dict = self._resolve_env_vars(self._raw_config)

        # Parse and validate with Pydantic
        self._resolved_config = Config(**resolved_dict)

        return self._resolved_config

    def _resolve_env_vars(self, obj: Any) -> Any:
        """Recursively resolve environment variables in config values.

        Supports ${VAR_NAME} and ${VAR_NAME:-default} syntax.

        Args:
            obj: Configuration object (dict, list, or scalar)

        Returns:
            Object with environment variables resolved
        """
        if isinstance(obj, dict):
            return {k: self._resolve_env_vars(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._resolve_env_vars(item) for item in obj]
        elif isinstance(obj, str):
            return self._resolve_string(obj)
        return obj

    def _resolve_string(self, value: str) -> str:
        """Resolve environment variables in a string value.

        Args:
            value: String potentially containing ${VAR} references

        Returns:
            String with variables resolved
        """

        def replace_var(match: re.Match) -> str:
            var_expr = match.group(1)
            # Handle default value syntax: ${VAR:-default}
            if ":-" in var_expr:
                var_name, default = var_expr.split(":-", 1)
                return os.environ.get(var_name, default)
            return os.environ.get(var_expr, match.group(0))

        return self.ENV_VAR_PATTERN.sub(replace_var, value)

    def get_config_hash(self) -> str:
        """Compute hash of resolved configuration for reproducibility.

        Returns:
            SHA256 hash of the serialized config
        """
        if self._resolved_config is None:
            raise ValueError("Config not loaded. Call load() first.")

        config_str = self._resolved_config.model_dump_json(indent=None)
        return hashlib.sha256(config_str.encode()).hexdigest()[:16]

    def save_resolved(self, output_path: Union[str, Path]) -> None:
        """Save resolved configuration to YAML file.

        Args:
            output_path: Path for the output YAML file
        """
        if self._resolved_config is None:
            raise ValueError("Config not loaded. Call load() first.")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to dict with proper serialization
        config_dict = self._config_to_serializable(
            self._resolved_config.model_dump()
        )

        with open(output_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

    def _config_to_serializable(self, obj: Any) -> Any:
        """Convert config values to YAML-serializable format.

        Args:
            obj: Object to convert

        Returns:
            Serializable object
        """
        if isinstance(obj, dict):
            return {k: self._config_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._config_to_serializable(item) for item in obj]
        elif isinstance(obj, (date, datetime)):
            return obj.isoformat()
        elif hasattr(obj, "value"):  # Enum
            return obj.value
        return obj


def load_config(
    config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Config:
    """Convenience function to load configuration.

    Args:
        config_path: Path to YAML config file (optional)
        overrides: Dictionary of values to override

    Returns:
        Validated Config object
    """
    loader = ConfigLoader(config_path)

    if config_path and Path(config_path).exists():
        with open(config_path) as f:
            raw_config = yaml.safe_load(f) or {}
    else:
        raw_config = {}

    # Apply overrides
    if overrides:
        raw_config = _deep_merge(raw_config, overrides)

    # Resolve environment variables
    resolved = loader._resolve_env_vars(raw_config)

    return Config(**resolved)


def resolve_config(config: Config, project_root: Path) -> Config:
    """Resolve relative paths in config to absolute paths.

    Args:
        config: Configuration object
        project_root: Project root directory

    Returns:
        Config with resolved paths
    """
    storage_dict = config.storage.model_dump()

    # Resolve storage paths
    for key in ["data_dir", "runs_dir", "models_dir"]:
        path = Path(storage_dict[key])
        if not path.is_absolute():
            storage_dict[key] = str(project_root / path)

    # Update config with resolved paths
    config_dict = config.model_dump()
    config_dict["storage"] = storage_dict

    return Config(**config_dict)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep merge two dictionaries.

    Args:
        base: Base dictionary
        override: Dictionary with overriding values

    Returns:
        Merged dictionary
    """
    result = base.copy()

    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value

    return result
