"""Utilities for mirroring RSL-RL runs to persistent storage."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
from typing import Any

from rsl_rl.runners import OnPolicyRunner


def copy_file_atomic(source: str | Path, destination: str | Path) -> None:
  """Copy a file and atomically publish it at the destination."""
  source_path = Path(source).resolve()
  destination_path = Path(destination).resolve()
  if source_path == destination_path:
    return
  destination_path.parent.mkdir(parents=True, exist_ok=True)
  temporary_path = destination_path.with_name(destination_path.name + ".tmp")
  shutil.copy2(source_path, temporary_path)
  os.replace(temporary_path, destination_path)


def sync_run_files(log_dir: str | Path, mirror_dir: str | Path) -> None:
  """Mirror checkpoints, configs and TensorBoard events for one run."""
  source_root = Path(log_dir).resolve()
  destination_root = Path(mirror_dir).resolve()
  if source_root == destination_root:
    return

  patterns = (
      "model_*.pt",
      "events.out.tfevents.*",
      "training_config.json",
      "run_metadata.json",
      "checkpoints/*.json",
  )
  for pattern in patterns:
    for source_path in source_root.glob(pattern):
      relative_path = source_path.relative_to(source_root)
      copy_file_atomic(source_path, destination_root / relative_path)


class SyncingOnPolicyRunner(OnPolicyRunner):
  """OnPolicyRunner that mirrors every completed checkpoint."""

  def __init__(
      self,
      *args: Any,
      mirror_dir: str | Path | None = None,
      **kwargs: Any,
  ) -> None:
    super().__init__(*args, **kwargs)
    self._mirror_dir = Path(mirror_dir).resolve() if mirror_dir else None

  def sync(self) -> None:
    if self._mirror_dir is None or self.logger.log_dir is None:
      return
    sync_run_files(self.logger.log_dir, self._mirror_dir)

  def save(self, path: str, infos: dict | None = None) -> None:
    super().save(path, infos)
    self.sync()
