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

from absl.testing import absltest
import jax
import jax.numpy as jp
import numpy as np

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


if __name__ == "__main__":
  absltest.main()
