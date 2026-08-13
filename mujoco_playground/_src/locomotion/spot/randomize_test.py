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
"""Tests for Spot locomotion domain randomization."""

import jax
import jax.numpy as jp
import numpy as np
from absl.testing import absltest, parameterized

from mujoco_playground._src import locomotion
from mujoco_playground._src.locomotion.spot import randomize


class SpotRandomizeTest(parameterized.TestCase):

  @parameterized.parameters(
      "SpotFlatTerrainJoystick", "SpotArmFlatTerrainJoystick"
  )
  def test_jitted_reset_and_step_preserve_public_shapes(
      self, env_name: str
  ) -> None:
    env = locomotion.load(env_name, config_overrides={"impl": "jax"})
    state = jax.jit(env.reset)(jax.random.PRNGKey(1))
    state = jax.jit(env.step)(state, jp.zeros(env.action_size))

    self.assertEqual(env.action_size, 12)
    self.assertEqual(state.obs["state"].shape, (81,))
    self.assertEqual(state.obs["privileged_state"].shape, (167,))
    self.assertTrue(np.isfinite(np.asarray(state.data.qpos)).all())
    self.assertTrue(np.isfinite(np.asarray(state.data.qvel)).all())
    self.assertTrue(np.isfinite(np.asarray(state.obs["state"])).all())
    self.assertTrue(
        np.isfinite(np.asarray(state.obs["privileged_state"])).all()
    )

  @parameterized.parameters(
      "SpotFlatTerrainJoystick", "SpotArmFlatTerrainJoystick"
  )
  def test_randomizer_is_registered_and_respects_bounds(
      self, env_name: str
  ) -> None:
    env = locomotion.load(env_name, config_overrides={"impl": "jax"})
    randomizer = locomotion.get_domain_randomizer(env_name)
    self.assertIsNotNone(randomizer)

    keys = jax.random.split(jax.random.PRNGKey(0), 8)
    randomized, _ = randomizer(env.mjx_model, keys)
    repeated, _ = randomizer(env.mjx_model, keys)

    for field in (
        "geom_friction",
        "body_ipos",
        "body_mass",
        "qpos0",
        "dof_frictionloss",
        "dof_armature",
    ):
      np.testing.assert_allclose(
          np.asarray(getattr(randomized, field)),
          np.asarray(getattr(repeated, field)),
      )

    floor_friction = np.asarray(
        randomized.geom_friction[:, randomize.FLOOR_GEOM_ID, 0]
    )
    self.assertTrue(np.all(floor_friction >= 0.4))
    self.assertTrue(np.all(floor_friction <= 1.0))

    original_friction = np.asarray(
        env.mjx_model.dof_frictionloss[randomize.LEG_DOF_SLICE]
    )
    leg_friction = np.asarray(
        randomized.dof_frictionloss[:, randomize.LEG_DOF_SLICE]
    )
    self.assertTrue(np.all(leg_friction >= original_friction * 0.9))
    self.assertTrue(np.all(leg_friction <= original_friction * 1.1))

    original_armature = np.asarray(
        env.mjx_model.dof_armature[randomize.LEG_DOF_SLICE]
    )
    leg_armature = np.asarray(
        randomized.dof_armature[:, randomize.LEG_DOF_SLICE]
    )
    self.assertTrue(np.all(leg_armature >= original_armature))
    self.assertTrue(np.all(leg_armature <= original_armature * 1.05))

    torso_offset = np.asarray(
        randomized.body_ipos[:, randomize.TORSO_BODY_ID]
        - env.mjx_model.body_ipos[randomize.TORSO_BODY_ID]
    )
    self.assertTrue(np.all(np.abs(torso_offset) <= 0.05))

    leg_qpos_delta = np.asarray(
        randomized.qpos0[:, randomize.LEG_QPOS_SLICE]
        - env.mjx_model.qpos0[randomize.LEG_QPOS_SLICE]
    )
    self.assertTrue(np.all(np.abs(leg_qpos_delta) <= 0.05))

    original_mass = np.asarray(env.mjx_model.body_mass)
    randomized_mass = np.asarray(randomized.body_mass)
    non_torso = np.arange(env.mjx_model.nbody) != randomize.TORSO_BODY_ID
    self.assertTrue(
        np.all(randomized_mass[:, non_torso] >= original_mass[non_torso] * 0.9)
    )
    self.assertTrue(
        np.all(randomized_mass[:, non_torso] <= original_mass[non_torso] * 1.1)
    )
    torso_mass = randomized_mass[:, randomize.TORSO_BODY_ID]
    original_torso_mass = original_mass[randomize.TORSO_BODY_ID]
    self.assertTrue(np.all(torso_mass >= original_torso_mass * 0.9 - 1.0))
    self.assertTrue(np.all(torso_mass <= original_torso_mass * 1.1 + 1.0))

    if env_name == "SpotArmFlatTerrainJoystick":
      arm_qpos0 = np.asarray(
          env.mjx_model.qpos0[randomize.LEG_QPOS_SLICE.stop :]
      )
      np.testing.assert_allclose(
          randomized.qpos0[:, randomize.LEG_QPOS_SLICE.stop :],
          np.broadcast_to(
              arm_qpos0,
              randomized.qpos0[:, randomize.LEG_QPOS_SLICE.stop :].shape,
          ),
      )
      arm_frictionloss = np.asarray(
          env.mjx_model.dof_frictionloss[randomize.LEG_DOF_SLICE.stop :]
      )
      np.testing.assert_allclose(
          randomized.dof_frictionloss[:, randomize.LEG_DOF_SLICE.stop :],
          np.broadcast_to(
              arm_frictionloss,
              randomized.dof_frictionloss[
                  :, randomize.LEG_DOF_SLICE.stop :
              ].shape,
          ),
      )
      arm_armature = np.asarray(
          env.mjx_model.dof_armature[randomize.LEG_DOF_SLICE.stop :]
      )
      np.testing.assert_allclose(
          randomized.dof_armature[:, randomize.LEG_DOF_SLICE.stop :],
          np.broadcast_to(
              arm_armature,
              randomized.dof_armature[:, randomize.LEG_DOF_SLICE.stop :].shape,
          ),
      )

  def test_randomizer_can_be_disabled(self) -> None:
    config = locomotion.get_default_config("SpotArmFlatTerrainJoystick")
    config.domain_randomization_config.enabled = False
    self.assertIsNone(
        locomotion.get_domain_randomizer(
            "SpotArmFlatTerrainJoystick", config=config
        )
    )

  def test_randomizer_uses_custom_ranges(self) -> None:
    env = locomotion.load(
        "SpotArmFlatTerrainJoystick", config_overrides={"impl": "jax"}
    )
    config = randomize.default_config()
    config.floor_friction_range = [0.55, 0.55]
    config.leg_frictionloss_scale_range = [1.0, 1.0]
    config.leg_armature_scale_range = [1.0, 1.0]
    config.torso_com_offset_range = [0.01, 0.01]
    config.body_mass_scale_range = [1.0, 1.0]
    config.torso_mass_delta_range = [0.2, 0.2]
    config.leg_qpos_offset_range = [-0.02, -0.02]
    keys = jax.random.split(jax.random.PRNGKey(4), 2)

    randomized, _ = randomize.domain_randomize(
        env.mjx_model, keys, config=config
    )

    np.testing.assert_allclose(
        randomized.geom_friction[:, randomize.FLOOR_GEOM_ID, 0], 0.55
    )
    expected_ipos = (
        np.asarray(env.mjx_model.body_ipos[randomize.TORSO_BODY_ID]) + 0.01
    )
    np.testing.assert_allclose(
        randomized.body_ipos[:, randomize.TORSO_BODY_ID],
        np.broadcast_to(expected_ipos, (len(keys), 3)),
    )
    expected_mass = np.full(
        len(keys),
        float(env.mjx_model.body_mass[randomize.TORSO_BODY_ID]) + 0.2,
    )
    np.testing.assert_allclose(
        randomized.body_mass[:, randomize.TORSO_BODY_ID], expected_mass
    )
    expected_qpos0 = (
        np.asarray(env.mjx_model.qpos0[randomize.LEG_QPOS_SLICE]) - 0.02
    )
    np.testing.assert_allclose(
        randomized.qpos0[:, randomize.LEG_QPOS_SLICE],
        np.broadcast_to(expected_qpos0, (len(keys), randomize.NUM_LEG_JOINTS)),
    )

  def test_randomizer_rejects_invalid_config(self) -> None:
    env = locomotion.load(
        "SpotArmFlatTerrainJoystick", config_overrides={"impl": "jax"}
    )
    keys = jax.random.split(jax.random.PRNGKey(5), 2)
    cases = (
        ("floor_friction_range", [-0.1, 0.5]),
        ("leg_frictionloss_scale_range", [0.0, 1.0]),
        ("leg_armature_scale_range", [1.1, 1.0]),
        ("torso_com_offset_range", [0.0, float("nan")]),
        ("body_mass_scale_range", [0.9]),
        ("torso_mass_delta_range", [-100.0, -100.0]),
    )
    for name, values in cases:
      with self.subTest(name=name), self.assertRaises(ValueError):
        config = randomize.default_config()
        config[name] = values
        randomize.domain_randomize(env.mjx_model, keys, config=config)


if __name__ == "__main__":
  absltest.main()
