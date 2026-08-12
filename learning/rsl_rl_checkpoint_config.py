"""Discover the effective configs stored beside an RSL-RL checkpoint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from ml_collections import config_dict


def _read_config(path: Path) -> config_dict.ConfigDict:
  with path.open(encoding="utf-8") as config_file:
    contents = json.load(config_file)
  if not isinstance(contents, dict):
    raise ValueError(f"Expected a JSON object in {path}")
  return config_dict.ConfigDict(contents)


def load_checkpoint_configs(
    env_name: str,
    checkpoint_path: str | Path,
    default_env_config: Callable[[str], config_dict.ConfigDict],
    default_training_config: Callable[[str], config_dict.ConfigDict],
) -> tuple[
    config_dict.ConfigDict,
    config_dict.ConfigDict,
    dict[str, str | None],
]:
  """Load saved configs, falling back to presets for legacy checkpoints."""
  checkpoint = Path(checkpoint_path).expanduser().resolve()
  run_dir = checkpoint.parent
  env_config_path = run_dir / "checkpoints" / "config.json"
  training_config_path = run_dir / "training_config.json"
  metadata_path = run_dir / "run_metadata.json"

  if metadata_path.is_file():
    with metadata_path.open(encoding="utf-8") as metadata_file:
      metadata = json.load(metadata_file)
    checkpoint_env_name = metadata.get("env_name")
    if checkpoint_env_name and checkpoint_env_name != env_name:
      raise ValueError(
          f"Checkpoint was trained for {checkpoint_env_name}, not {env_name}"
      )

  if env_config_path.is_file():
    env_config = _read_config(env_config_path)
    env_config_source = str(env_config_path)
  else:
    env_config = default_env_config(env_name)
    env_config_source = None

  if training_config_path.is_file():
    training_config = _read_config(training_config_path)
    training_config_source = str(training_config_path)
  else:
    training_config = default_training_config(env_name)
    training_config_source = None

  return env_config, training_config, {
      "environment": env_config_source,
      "training": training_config_source,
  }
