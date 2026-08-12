"""Shared utilities for validated RSL-RL configuration overrides."""

from __future__ import annotations

import json

from ml_collections import config_dict


def parse_config_overrides(
    serialized_overrides: str | None, flag_name: str
) -> dict[str, object]:
  """Parse a flattened JSON override map from a command-line flag."""
  if not serialized_overrides:
    return {}
  try:
    overrides = json.loads(serialized_overrides)
  except json.JSONDecodeError as error:
    raise ValueError(f"--{flag_name} must contain valid JSON") from error
  if not isinstance(overrides, dict):
    raise ValueError(f"--{flag_name} must be a JSON object")
  if not all(isinstance(key, str) for key in overrides):
    raise ValueError(f"--{flag_name} keys must be strings")
  return overrides


def apply_config_overrides(
    config: config_dict.ConfigDict,
    overrides: dict[str, object],
    flag_name: str,
) -> None:
  """Apply only valid flattened overrides to an existing config."""
  if not overrides:
    return
  config.lock()
  try:
    config.update_from_flattened_dict(overrides)
  except (KeyError, TypeError, ValueError) as error:
    raise ValueError(f"Invalid --{flag_name}: {error}") from error
  finally:
    config.unlock()


def apply_operational_settings(
    config: config_dict.ConfigDict,
    *,
    seed: int,
    run_name: str,
    load_run_name: str | None,
    checkpoint_num: int,
    max_iterations: int | None,
    save_interval: int | None,
) -> None:
  """Apply session flags after generic overrides to define precedence."""
  config.seed = seed
  config.run_name = run_name
  config.resume = load_run_name is not None
  config.load_run = load_run_name if load_run_name else "-1"
  config.checkpoint = checkpoint_num
  if max_iterations is not None:
    config.max_iterations = max_iterations
  if save_interval is not None:
    config.save_interval = save_interval
