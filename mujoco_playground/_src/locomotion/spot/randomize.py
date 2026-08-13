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
import numpy as np
from ml_collections import config_dict
from mujoco import mjx

FLOOR_GEOM_ID = 0
TORSO_BODY_ID = 1
LEG_QPOS_SLICE = slice(7, 19)
LEG_DOF_SLICE = slice(6, 18)
NUM_LEG_JOINTS = 12


def default_config() -> config_dict.ConfigDict:
  """Returns the default Spot dynamics-randomization ranges."""
  return config_dict.create(
      enabled=True,
      floor_friction_range=[0.4, 1.0],
      leg_frictionloss_scale_range=[0.9, 1.1],
      leg_armature_scale_range=[1.0, 1.05],
      torso_com_offset_range=[-0.05, 0.05],
      body_mass_scale_range=[0.9, 1.1],
      torso_mass_delta_range=[-1.0, 1.0],
      leg_qpos_offset_range=[-0.05, 0.05],
  )


def _validated_range(
    config: config_dict.ConfigDict,
    name: str,
    *,
    nonnegative: bool = False,
    positive: bool = False,
) -> tuple[float, float]:
  values = np.asarray(config[name], dtype=np.float64)
  if values.shape != (2,) or not np.isfinite(values).all():
    raise ValueError(f"domain_randomization_config.{name} must be finite [min, max]")
  lower, upper = float(values[0]), float(values[1])
  if lower > upper:
    raise ValueError(f"domain_randomization_config.{name} must satisfy min <= max")
  if nonnegative and lower < 0.0:
    raise ValueError(f"domain_randomization_config.{name} must be nonnegative")
  if positive and lower <= 0.0:
    raise ValueError(f"domain_randomization_config.{name} must be positive")
  return lower, upper


def domain_randomize(
    model: mjx.Model,
    rng: jax.Array,
    config: config_dict.ConfigDict | None = None,
):
  """Randomizes a batch of Spot models while leaving arm joints unchanged."""
  config = config or default_config()
  floor_friction_range = _validated_range(
      config, "floor_friction_range", nonnegative=True
  )
  frictionloss_scale_range = _validated_range(
      config, "leg_frictionloss_scale_range", positive=True
  )
  armature_scale_range = _validated_range(
      config, "leg_armature_scale_range", positive=True
  )
  torso_com_offset_range = _validated_range(config, "torso_com_offset_range")
  body_mass_scale_range = _validated_range(
      config, "body_mass_scale_range", positive=True
  )
  torso_mass_delta_range = _validated_range(config, "torso_mass_delta_range")
  leg_qpos_offset_range = _validated_range(config, "leg_qpos_offset_range")

  min_torso_mass = (
      float(np.asarray(model.body_mass[TORSO_BODY_ID]))
      * body_mass_scale_range[0]
      + torso_mass_delta_range[0]
  )
  if min_torso_mass <= 0.0:
    raise ValueError(
        "domain randomization can produce a nonpositive torso mass"
    )

  @jax.vmap
  def rand_dynamics(rng):
    rng, key = jax.random.split(rng)
    geom_friction = model.geom_friction.at[FLOOR_GEOM_ID, 0].set(
        jax.random.uniform(
            key, minval=floor_friction_range[0], maxval=floor_friction_range[1]
        )
    )

    rng, key = jax.random.split(rng)
    leg_frictionloss = model.dof_frictionloss[LEG_DOF_SLICE]
    leg_frictionloss *= jax.random.uniform(
        key,
        shape=(NUM_LEG_JOINTS,),
        minval=frictionloss_scale_range[0],
        maxval=frictionloss_scale_range[1],
    )
    dof_frictionloss = model.dof_frictionloss.at[LEG_DOF_SLICE].set(
        leg_frictionloss
    )

    rng, key = jax.random.split(rng)
    leg_armature = model.dof_armature[LEG_DOF_SLICE]
    leg_armature *= jax.random.uniform(
        key,
        shape=(NUM_LEG_JOINTS,),
        minval=armature_scale_range[0],
        maxval=armature_scale_range[1],
    )
    dof_armature = model.dof_armature.at[LEG_DOF_SLICE].set(leg_armature)

    rng, key = jax.random.split(rng)
    torso_offset = jax.random.uniform(
        key,
        (3,),
        minval=torso_com_offset_range[0],
        maxval=torso_com_offset_range[1],
    )
    body_ipos = model.body_ipos.at[TORSO_BODY_ID].set(
        model.body_ipos[TORSO_BODY_ID] + torso_offset
    )

    rng, key = jax.random.split(rng)
    mass_scale = jax.random.uniform(
        key,
        shape=(model.nbody,),
        minval=body_mass_scale_range[0],
        maxval=body_mass_scale_range[1],
    )
    body_mass = model.body_mass * mass_scale

    rng, key = jax.random.split(rng)
    torso_mass_delta = jax.random.uniform(
        key,
        minval=torso_mass_delta_range[0],
        maxval=torso_mass_delta_range[1],
    )
    body_mass = body_mass.at[TORSO_BODY_ID].add(torso_mass_delta)

    rng, key = jax.random.split(rng)
    leg_qpos_delta = jax.random.uniform(
        key,
        shape=(NUM_LEG_JOINTS,),
        minval=leg_qpos_offset_range[0],
        maxval=leg_qpos_offset_range[1],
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
