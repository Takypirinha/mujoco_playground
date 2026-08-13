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
"""Domain randomization for the Spot locomotion environments."""

import jax
from mujoco import mjx

FLOOR_GEOM_ID = 0
TORSO_BODY_ID = 1
LEG_QPOS_SLICE = slice(7, 19)
LEG_DOF_SLICE = slice(6, 18)
NUM_LEG_JOINTS = 12


def domain_randomize(model: mjx.Model, rng: jax.Array):
  """Randomizes a batch of Spot models while leaving arm joints unchanged."""

  @jax.vmap
  def rand_dynamics(rng):
    rng, key = jax.random.split(rng)
    geom_friction = model.geom_friction.at[FLOOR_GEOM_ID, 0].set(
        jax.random.uniform(key, minval=0.4, maxval=1.0)
    )

    rng, key = jax.random.split(rng)
    leg_frictionloss = model.dof_frictionloss[LEG_DOF_SLICE]
    leg_frictionloss *= jax.random.uniform(
        key, shape=(NUM_LEG_JOINTS,), minval=0.9, maxval=1.1
    )
    dof_frictionloss = model.dof_frictionloss.at[LEG_DOF_SLICE].set(
        leg_frictionloss
    )

    rng, key = jax.random.split(rng)
    leg_armature = model.dof_armature[LEG_DOF_SLICE]
    leg_armature *= jax.random.uniform(
        key, shape=(NUM_LEG_JOINTS,), minval=1.0, maxval=1.05
    )
    dof_armature = model.dof_armature.at[LEG_DOF_SLICE].set(leg_armature)

    rng, key = jax.random.split(rng)
    torso_offset = jax.random.uniform(key, (3,), minval=-0.05, maxval=0.05)
    body_ipos = model.body_ipos.at[TORSO_BODY_ID].set(
        model.body_ipos[TORSO_BODY_ID] + torso_offset
    )

    rng, key = jax.random.split(rng)
    mass_scale = jax.random.uniform(
        key, shape=(model.nbody,), minval=0.9, maxval=1.1
    )
    body_mass = model.body_mass * mass_scale

    rng, key = jax.random.split(rng)
    torso_mass_delta = jax.random.uniform(key, minval=-1.0, maxval=1.0)
    body_mass = body_mass.at[TORSO_BODY_ID].add(torso_mass_delta)

    rng, key = jax.random.split(rng)
    leg_qpos_delta = jax.random.uniform(
        key, shape=(NUM_LEG_JOINTS,), minval=-0.05, maxval=0.05
    )
    qpos0 = model.qpos0.at[LEG_QPOS_SLICE].add(leg_qpos_delta)

    return (
        geom_friction,
        body_ipos,
        body_mass,
        qpos0,
        dof_frictionloss,
        dof_armature,
    )

  (
      geom_friction,
      body_ipos,
      body_mass,
      qpos0,
      dof_frictionloss,
      dof_armature,
  ) = rand_dynamics(rng)

  in_axes = jax.tree_util.tree_map(lambda _: None, model)
  in_axes = in_axes.tree_replace({
      "geom_friction": 0,
      "body_ipos": 0,
      "body_mass": 0,
      "qpos0": 0,
      "dof_frictionloss": 0,
      "dof_armature": 0,
  })
  randomized_model = model.tree_replace({
      "geom_friction": geom_friction,
      "body_ipos": body_ipos,
      "body_mass": body_mass,
      "qpos0": qpos0,
      "dof_frictionloss": dof_frictionloss,
      "dof_armature": dof_armature,
  })
  return randomized_model, in_axes
