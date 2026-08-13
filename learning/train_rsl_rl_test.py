"""Tests for RSL-RL configuration overrides."""

from pathlib import Path

from absl.testing import absltest
from ml_collections import config_dict

from learning import rsl_rl_config_utils


class ConfigOverridesTest(absltest.TestCase):

  def test_trainer_forwards_effective_action_repeat(self) -> None:
    trainer_source = (
        Path(__file__).with_name("train_rsl_rl.py").read_text(encoding="utf-8")
    )
    self.assertIn("env_cfg.action_repeat,", trainer_source)

  def test_trainer_forwards_effective_config_to_randomizer(self) -> None:
    trainer_source = (
        Path(__file__).with_name("train_rsl_rl.py").read_text(encoding="utf-8")
    )
    self.assertIn(
        "registry.get_domain_randomizer(_ENV_NAME.value, config=env_cfg)",
        trainer_source,
    )

  def test_jax_trainer_forwards_effective_config_to_randomizer(self) -> None:
    trainer_source = Path(__file__).with_name("train_jax_ppo.py").read_text(
        encoding="utf-8"
    )
    self.assertIn("_ENV_NAME.value, config=env_cfg", trainer_source)

  def test_parse_config_overrides_accepts_flattened_object(self) -> None:
    overrides = rsl_rl_config_utils.parse_config_overrides(
        '{"algorithm.learning_rate": 0.0001}',
        "training_config_overrides",
    )

    self.assertEqual(overrides, {"algorithm.learning_rate": 0.0001})

  def test_parse_config_overrides_rejects_non_object(self) -> None:
    with self.assertRaisesRegex(ValueError, "must be a JSON object"):
      rsl_rl_config_utils.parse_config_overrides(
          '["algorithm.learning_rate"]', "training_config_overrides"
      )

  def test_apply_config_overrides_updates_existing_nested_value(self) -> None:
    config = config_dict.create(
        algorithm=config_dict.create(learning_rate=3e-4)
    )

    rsl_rl_config_utils.apply_config_overrides(
        config,
        {"algorithm.learning_rate": 1e-4},
        "training_config_overrides",
    )

    self.assertEqual(config.algorithm.learning_rate, 1e-4)

  def test_apply_config_overrides_rejects_unknown_key(self) -> None:
    config = config_dict.create(
        algorithm=config_dict.create(learning_rate=3e-4)
    )

    with self.assertRaisesRegex(ValueError, "training_config_overrides"):
      rsl_rl_config_utils.apply_config_overrides(
          config,
          {"algorithm.unknown": 1},
          "training_config_overrides",
      )

  def test_operational_settings_take_precedence(self) -> None:
    config = config_dict.create(
        seed=99,
        run_name="preset",
        resume=False,
        load_run="-1",
        checkpoint=-1,
        max_iterations=10_000,
        save_interval=50,
    )
    rsl_rl_config_utils.apply_config_overrides(
        config,
        {"max_iterations": 2000, "save_interval": 100},
        "training_config_overrides",
    )

    rsl_rl_config_utils.apply_operational_settings(
        config,
        seed=7,
        run_name="destination",
        load_run_name="source",
        checkpoint_num=4049,
        max_iterations=250,
        save_interval=25,
    )

    self.assertEqual(config.seed, 7)
    self.assertEqual(config.run_name, "destination")
    self.assertTrue(config.resume)
    self.assertEqual(config.load_run, "source")
    self.assertEqual(config.checkpoint, 4049)
    self.assertEqual(config.max_iterations, 250)
    self.assertEqual(config.save_interval, 25)


if __name__ == "__main__":
  absltest.main()
