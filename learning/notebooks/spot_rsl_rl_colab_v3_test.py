"""Static checks for the configurable Spot RSL-RL Colab v3 notebook."""

import ast
import json
from pathlib import Path

from absl.testing import absltest


class SpotRslRlColabV3NotebookTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.path = Path(__file__).with_name("spot_rsl_rl_colab_v3.ipynb")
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

  def _assigned_dict_keys(self, marker: str, variable: str) -> set[str]:
    assignment = next(
        node
        for node in ast.parse(self._source_containing(marker)).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == variable
    )
    return {ast.literal_eval(key) for key in assignment.value.keys}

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

  def test_badge_revision_and_import_path_target_v3(self) -> None:
    sources = [
        "".join(cell.get("source", [])) for cell in self.notebook["cells"]
    ]
    self.assertIn("spot_rsl_rl_colab_v3.ipynb", sources[0])
    self.assertIn("REVISION = 'spotarm-reward-upgrade'", "\n".join(sources))
    path_index = next(
        index for index, source in enumerate(sources) if "sys.path.insert" in source
    )
    import_index = next(
        index
        for index, source in enumerate(sources)
        if "from mujoco_playground import registry" in source
    )
    self.assertLess(path_index, import_index)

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

  def test_new_reward_forms_are_described_and_individually_gated(self) -> None:
    source = self._source_containing("OVERRIDE_POSTURE =")
    expected = {
        "OVERRIDE_POSTURE",
        "OVERRIDE_STAND_STILL",
        "OVERRIDE_DOF_POS_LIMITS",
        "OVERRIDE_SOFT_JOINT_POS_LIMIT_FACTOR",
    }
    for variable in expected:
      self.assertIn(f"{variable} = False", source)
      self.assertIn(f"if {variable}:", source)
    self.assertGreaterEqual(source.count("# @markdown"), len(expected))

  def test_reset_and_domain_forms_cover_every_public_range(self) -> None:
    self.assertEqual(
        self._assigned_dict_keys("RESET_OVERRIDES =", "RESET_OVERRIDES"),
        {"enabled", "xy_range", "yaw_range", "base_velocity_range"},
    )
    self.assertEqual(
        self._assigned_dict_keys(
            "DOMAIN_RANDOMIZATION_OVERRIDES =",
            "DOMAIN_RANDOMIZATION_OVERRIDES",
        ),
        {
            "enabled",
            "floor_friction_range",
            "leg_frictionloss_scale_range",
            "leg_armature_scale_range",
            "torso_com_offset_range",
            "body_mass_scale_range",
            "torso_mass_delta_range",
            "leg_qpos_offset_range",
        },
    )
    source = self.path.read_text(encoding="utf-8")
    self.assertIn("ENABLE_RANDOM_RESET = True", source)
    self.assertIn("ENABLE_DOMAIN_RANDOMIZATION = True", source)
    self.assertGreaterEqual(source.count("# @markdown"), 15)

  def test_optional_ranges_are_validated_before_training(self) -> None:
    source = self._source_containing("def optional_range")
    function = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "optional_range"
    )
    namespace = {"math": __import__("math")}
    module = ast.fix_missing_locations(
        ast.Module(body=[function], type_ignores=[])
    )
    exec(compile(module, "<optional_range>", "exec"), namespace)
    optional_range = namespace["optional_range"]

    self.assertIsNone(optional_range(False, 2.0, 1.0, "ignored"))
    self.assertEqual(optional_range(True, -0.5, 0.5, "valid"), [-0.5, 0.5])
    with self.assertRaises(ValueError):
      optional_range(True, 1.0, -1.0, "reversed")
    with self.assertRaises(ValueError):
      optional_range(True, 0.0, 1.0, "scale", positive=True)

  def test_override_groups_are_forwarded_to_environment_config(self) -> None:
    source = self._source_containing("def collect_overrides")
    self.assertIn("('reset_config', RESET_OVERRIDES)", source)
    self.assertIn(
        "('domain_randomization_config', DOMAIN_RANDOMIZATION_OVERRIDES)",
        source,
    )
    self.assertIn("INACTIVE_RANDOMIZATION_OVERRIDES", source)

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
