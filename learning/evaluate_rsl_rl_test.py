"""Tests for RSL-RL checkpoint configuration discovery."""

import json
from pathlib import Path

from absl.testing import absltest
from ml_collections import config_dict

from learning import rsl_rl_checkpoint_config


class CheckpointConfigsTest(absltest.TestCase):

  def _checkpoint(self) -> Path:
    run_dir = Path(self.create_tempdir("run").full_path)
    checkpoint = run_dir / "model_100.pt"
    checkpoint.touch()
    return checkpoint

  def test_loads_configs_saved_beside_checkpoint(self) -> None:
    checkpoint = self._checkpoint()
    (checkpoint.parent / "checkpoints").mkdir()
    (checkpoint.parent / "checkpoints" / "config.json").write_text(
        json.dumps({"episode_length": 321, "impl": "jax"}),
        encoding="utf-8",
    )
    (checkpoint.parent / "training_config.json").write_text(
        json.dumps({"empirical_normalization": False}), encoding="utf-8"
    )
    (checkpoint.parent / "run_metadata.json").write_text(
        json.dumps({"env_name": "SpotArmFlatTerrainJoystick"}),
        encoding="utf-8",
    )

    env_config, training_config, sources = (
        rsl_rl_checkpoint_config.load_checkpoint_configs(
            "SpotArmFlatTerrainJoystick",
            checkpoint,
            lambda unused_name: config_dict.ConfigDict(),
            lambda unused_name: config_dict.ConfigDict(),
        )
    )

    self.assertEqual(env_config.episode_length, 321)
    self.assertFalse(training_config.empirical_normalization)
    self.assertEqual(
        sources["environment"],
        str(checkpoint.parent / "checkpoints" / "config.json"),
    )

  def test_legacy_checkpoint_uses_presets(self) -> None:
    checkpoint = self._checkpoint()
    default_env = config_dict.create(episode_length=1000)
    default_training = config_dict.create(empirical_normalization=True)

    env_config, training_config, sources = (
        rsl_rl_checkpoint_config.load_checkpoint_configs(
            "SpotArmFlatTerrainJoystick",
            checkpoint,
            lambda unused_name: default_env,
            lambda unused_name: default_training,
        )
    )

    self.assertIs(env_config, default_env)
    self.assertIs(training_config, default_training)
    self.assertEqual(sources, {"environment": None, "training": None})

  def test_rejects_environment_mismatch(self) -> None:
    checkpoint = self._checkpoint()
    (checkpoint.parent / "run_metadata.json").write_text(
        json.dumps({"env_name": "SpotFlatTerrainJoystick"}),
        encoding="utf-8",
    )

    with self.assertRaisesRegex(ValueError, "Checkpoint was trained for"):
      rsl_rl_checkpoint_config.load_checkpoint_configs(
          "SpotArmFlatTerrainJoystick",
          checkpoint,
          lambda unused_name: config_dict.ConfigDict(),
          lambda unused_name: config_dict.ConfigDict(),
      )


if __name__ == "__main__":
  absltest.main()
