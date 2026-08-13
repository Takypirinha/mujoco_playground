"""Static checks for the version-controlled Spot RSL-RL Colab notebook."""

import ast
import json
from pathlib import Path

from absl.testing import absltest


class SpotRslRlColabNotebookTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.path = Path(__file__).with_name("spot_rsl_rl_colab_v2.ipynb")
    self.notebook = json.loads(self.path.read_text(encoding="utf-8"))

  def _source_containing(self, marker: str) -> str:
    return next(
        "".join(cell.get("source", []))
        for cell in self.notebook["cells"]
        if marker in "".join(cell.get("source", []))
    )

  def _literal_assignments(self, marker: str) -> dict[str, object]:
    assignments = {}
    for node in ast.parse(self._source_containing(marker)).body:
      if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        assignments[node.targets[0].id] = ast.literal_eval(node.value)
    return assignments

  def test_notebook_is_clean_and_reviewable(self) -> None:
    self.assertLess(self.path.stat().st_size, 100_000)
    for cell in self.notebook["cells"]:
      self.assertNotIn("resources", cell.get("metadata", {}).get("colab", {}))
      if cell["cell_type"] == "code":
        self.assertIsNone(cell["execution_count"])
        self.assertEmpty(cell["outputs"])

  def test_campaign_is_defined_before_restore(self) -> None:
    sources = [
        "".join(cell.get("source", [])) for cell in self.notebook["cells"]
    ]
    campaign_index = next(
        index for index, source in enumerate(sources) if "RUN_NAME =" in source
    )
    restore_index = next(
        index
        for index, source in enumerate(sources)
        if "Nessun checkpoint trovato" in source
    )
    self.assertLess(campaign_index, restore_index)

  def test_tensorboard_and_paths_are_dynamic(self) -> None:
    source = self.path.read_text(encoding="utf-8")
    self.assertEqual(source.count("%load_ext tensorboard"), 1)
    self.assertIn("%tensorboard --logdir {run_dir}", source)
    self.assertNotIn("SpotArmFlatTerrainJoystick-finetune-seed1", source)

  def test_all_existing_reward_parameters_are_exposed(self) -> None:
    assignments = self._literal_assignments("REWARD_SCALE_OVERRIDES")
    self.assertEqual(
        set(assignments["REWARD_SCALE_OVERRIDES"]),
        {
            "tracking_lin_vel",
            "tracking_ang_vel",
            "lin_vel_z",
            "ang_vel_xy",
            "orientation",
            "termination",
            "posture",
            "stand_still",
            "dof_pos_limits",
            "torques",
            "action_rate",
            "energy",
            "feet_slip",
            "feet_clearance",
            "feet_height",
            "feet_air_time",
        },
    )
    self.assertEqual(
        set(assignments["REWARD_SHAPING_OVERRIDES"]),
        {"tracking_sigma", "max_foot_height"},
    )

  def test_environment_and_ppo_catalogs_are_complete(self) -> None:
    assignments = self._literal_assignments("REWARD_SCALE_OVERRIDES")
    self.assertEqual(
        set(assignments["ENVIRONMENT_OVERRIDES"]),
        {
            "ctrl_dt",
            "sim_dt",
            "episode_length",
            "Kp",
            "Kd",
            "early_termination",
            "action_repeat",
            "action_scale",
            "history_len",
            "soft_joint_pos_limit_factor",
        },
    )
    self.assertEqual(
        set(assignments["ALGORITHM_OVERRIDES"]),
        {
            "value_loss_coef",
            "use_clipped_value_loss",
            "clip_param",
            "entropy_coef",
            "num_learning_epochs",
            "num_mini_batches",
            "learning_rate",
            "schedule",
            "gamma",
            "lam",
            "desired_kl",
            "max_grad_norm",
        },
    )
    for group_name in (
        "REWARD_SCALE_OVERRIDES",
        "REWARD_SHAPING_OVERRIDES",
        "OBSERVATION_NOISE_OVERRIDES",
        "COMMAND_OVERRIDES",
        "PERTURBATION_OVERRIDES",
        "ENVIRONMENT_OVERRIDES",
        "ADVANCED_ENVIRONMENT_OVERRIDES",
        "POLICY_OVERRIDES",
        "ALGORITHM_OVERRIDES",
        "RUNNER_OVERRIDES",
    ):
      self.assertTrue(
          all(value is None for value in assignments[group_name].values())
      )

  def test_collect_overrides_filters_none_and_adds_prefix(self) -> None:
    source = self._source_containing("def collect_overrides")
    function = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
        and node.name == "collect_overrides"
    )
    namespace = {}
    module = ast.fix_missing_locations(
        ast.Module(body=[function], type_ignores=[])
    )
    exec(compile(module, "<collect_overrides>", "exec"), namespace)

    overrides = namespace["collect_overrides"]([
        ("algorithm", {"gamma": None, "lam": 0.9}),
        ("", {"num_steps_per_env": 32}),
    ])

    self.assertEqual(overrides, {"algorithm.lam": 0.9, "num_steps_per_env": 32})

  def test_backend_is_forwarded_to_training_and_evaluation(self) -> None:
    source = self.path.read_text(encoding="utf-8")
    self.assertIn("IMPL = 'jax'", source)
    self.assertEqual(source.count("f'--impl={IMPL}'"), 2)


if __name__ == "__main__":
  absltest.main()
