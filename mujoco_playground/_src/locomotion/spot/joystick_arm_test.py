# Copyright 2026
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for the fixed-arm Spot joystick environment."""

import jax
import jax.numpy as jp
import numpy as np
from absl.testing import absltest

from mujoco_playground._src import locomotion
from mujoco_playground._src.locomotion.spot import spot_constants as consts


class SpotArmJoystickTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.env = locomotion.load(
        "SpotArmFlatTerrainJoystick", config_overrides={"impl": "jax"}
    )

  def test_public_policy_shapes_remain_checkpoint_compatible(self) -> None:
    self.assertEqual(self.env.action_size, 12)
    self.assertEqual(self.env.mj_model.nu, 19)
    self.assertEqual(self.env.observation_size["state"], (81,))
    self.assertEqual(self.env.observation_size["privileged_state"], (167,))

  def test_model_contains_arm_mass_and_preserves_leg_order(self) -> None:
    actuator_names = [
        self.env.mj_model.actuator(i).name for i in range(self.env.mj_model.nu)
    ]
    self.assertSequenceEqual(actuator_names[:12], consts.LEG_JOINTS)
    self.assertAlmostEqual(
        float(self.env.mj_model.body_subtreemass[0]), 56.351001, places=5
    )

  def test_jitted_step_holds_arm_home_and_stays_finite(self) -> None:
    state = jax.jit(self.env.reset)(jax.random.PRNGKey(0))
    step = jax.jit(self.env.step)
    for _ in range(10):
      state = step(state, jp.zeros(self.env.action_size))

    np.testing.assert_allclose(
        state.data.qpos[-7:], np.asarray(consts.ARM_HOME), atol=2e-6
    )
    self.assertTrue(np.isfinite(np.asarray(state.obs["state"])).all())
    self.assertTrue(
        np.isfinite(np.asarray(state.obs["privileged_state"])).all()
    )

  def test_reward_regularizers_match_their_definitions(self) -> None:
    home = self.env._default_pose
    displaced = home.at[0].add(0.2).at[2].add(0.3)

    self.assertAlmostEqual(float(self.env._reward_posture(home)), 1.0)
    expected_posture = np.exp(-(0.2**2 + 0.1 * 0.3**2))
    self.assertAlmostEqual(
        float(self.env._reward_posture(displaced)), expected_posture, places=6
    )

    zero_command = jp.zeros(3)
    moving_command = jp.array([0.2, 0.0, 0.0])
    expected_distance = 0.2 + 0.3
    self.assertAlmostEqual(
        float(self.env._cost_stand_still(zero_command, displaced)),
        expected_distance,
        places=6,
    )
    self.assertEqual(
        float(self.env._cost_stand_still(moving_command, displaced)), 0.0
    )

  def test_soft_joint_limits_are_physical_and_piecewise_linear(self) -> None:
    physical_limits = np.asarray(
        self.env.mj_model.jnt_range[
            [self.env.mj_model.joint(name).id for name in consts.LEG_JOINTS]
        ]
    )
    soft_lowers = np.asarray(self.env._soft_lowers)
    soft_uppers = np.asarray(self.env._soft_uppers)
    home = np.asarray(self.env._default_pose)

    self.assertTrue(np.all(physical_limits[:, 0] < soft_lowers))
    self.assertTrue(np.all(soft_lowers < home))
    self.assertTrue(np.all(home < soft_uppers))
    self.assertTrue(np.all(soft_uppers < physical_limits[:, 1]))
    self.assertEqual(
        float(self.env._cost_joint_pos_limits(jp.array(home))), 0.0
    )

    below = self.env._soft_lowers.at[0].add(-0.1)
    above = self.env._soft_uppers.at[1].add(0.2)
    self.assertAlmostEqual(
        float(self.env._cost_joint_pos_limits(below)), 0.1, places=6
    )
    self.assertAlmostEqual(
        float(self.env._cost_joint_pos_limits(above)), 0.2, places=6
    )

  def test_random_reset_is_bounded_reproducible_and_keeps_arm_home(
      self,
  ) -> None:
    reset = jax.jit(self.env.reset)
    state = reset(jax.random.PRNGKey(7))
    repeated = reset(jax.random.PRNGKey(7))
    different = reset(jax.random.PRNGKey(8))

    np.testing.assert_allclose(state.data.qpos, repeated.data.qpos)
    np.testing.assert_allclose(state.data.qvel, repeated.data.qvel)
    self.assertFalse(
        np.allclose(
            np.asarray(state.data.qpos), np.asarray(different.data.qpos)
        )
    )
    self.assertFalse(
        np.allclose(
            np.asarray(state.data.qvel), np.asarray(different.data.qvel)
        )
    )

    dxy = np.asarray(state.data.qpos[:2] - self.env._init_q[:2])
    self.assertTrue(np.all(np.abs(dxy) <= 0.5))
    self.assertTrue(np.all(np.abs(np.asarray(state.data.qvel[:6])) <= 0.5))
    np.testing.assert_allclose(
        state.data.qpos[self.env._leg_qpos_ids], self.env._default_pose
    )
    np.testing.assert_allclose(
        state.data.qpos[self.env._arm_qpos_ids], consts.ARM_HOME
    )
    np.testing.assert_allclose(state.data.qvel[self.env._arm_dof_ids], 0.0)
    np.testing.assert_allclose(state.info["last_act"], 0.0)
    np.testing.assert_allclose(state.info["last_last_act"], 0.0)
    np.testing.assert_allclose(state.info["qpos_error_history"], 0.0)

  def test_reset_can_be_disabled(self) -> None:
    env = locomotion.load(
        "SpotArmFlatTerrainJoystick",
        config_overrides={"impl": "jax", "reset_config.enabled": False},
    )
    reset = jax.jit(env.reset)
    first = reset(jax.random.PRNGKey(1))
    second = reset(jax.random.PRNGKey(2))

    np.testing.assert_allclose(first.data.qpos, env._init_q)
    np.testing.assert_allclose(second.data.qpos, env._init_q)
    np.testing.assert_allclose(first.data.qvel, 0.0)
    np.testing.assert_allclose(second.data.qvel, 0.0)

  def test_reset_uses_custom_ranges(self) -> None:
    env = locomotion.load(
        "SpotArmFlatTerrainJoystick",
        config_overrides={
            "impl": "jax",
            "reset_config.xy_range": [0.1, 0.2],
            "reset_config.yaw_range": [0.0, 0.0],
            "reset_config.base_velocity_range": [-0.2, -0.1],
        },
    )
    state = jax.jit(env.reset)(jax.random.PRNGKey(3))
    dxy = np.asarray(state.data.qpos[:2] - env._init_q[:2])

    self.assertTrue(np.all(dxy >= 0.1))
    self.assertTrue(np.all(dxy <= 0.2))
    np.testing.assert_allclose(state.data.qpos[3:7], env._init_q[3:7])
    self.assertTrue(np.all(np.asarray(state.data.qvel[:6]) >= -0.2))
    self.assertTrue(np.all(np.asarray(state.data.qvel[:6]) <= -0.1))

  def test_reset_rejects_invalid_ranges(self) -> None:
    for overrides in (
        {"reset_config.xy_range": [0.5, -0.5]},
        {"reset_config.yaw_range": [0.0, float("inf")]},
        {"reset_config.base_velocity_range": [0.0]},
    ):
      with self.subTest(overrides=overrides), self.assertRaises(ValueError):
        locomotion.load(
            "SpotArmFlatTerrainJoystick",
            config_overrides={"impl": "jax", **overrides},
        )


if __name__ == "__main__":
  absltest.main()
