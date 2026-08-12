"""Numerical evaluation for RSL-RL Spot locomotion checkpoints."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
import time

from absl import app
from absl import flags
import jax
import jax.numpy as jp
import numpy as np
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict
import torch

from learning.rsl_rl_checkpoint_config import load_checkpoint_configs
from mujoco_playground import registry
from mujoco_playground import wrapper_torch
from mujoco_playground.config import locomotion_params


_ENV_NAME = flags.DEFINE_string(
    "env_name", "SpotFlatTerrainJoystick", "Environment to evaluate."
)
_CHECKPOINT = flags.DEFINE_string(
    "checkpoint", None, "Path to model_<iteration>.pt."
)
_OUTPUT = flags.DEFINE_string(
    "output", "evaluation.csv", "Destination CSV path."
)
_EPISODES = flags.DEFINE_integer(
    "episodes", 5, "Episodes to evaluate for every command."
)
_MAX_STEPS = flags.DEFINE_integer(
    "max_steps",
    None,
    "Optional evaluation horizon shorter than the environment episode.",
)
_SEED = flags.DEFINE_integer("seed", 1001, "First evaluation seed.")
_DEVICE = flags.DEFINE_string("device", "cuda:0", "PyTorch device.")
_IMPL = flags.DEFINE_enum("impl", "jax", ["jax", "warp"], "MJX backend.")
_COMMANDS = flags.DEFINE_string(
    "commands",
    "[[0,0,0],[0.5,0,0],[-0.5,0,0],[0,0.4,0],"
    "[0,-0.4,0],[0,0,0.6],[0.5,0,0.5]]",
    "JSON list of [vx, vy, wz] commands.",
)


def _mean_summary(rows: list[dict[str, float]]) -> dict[str, object]:
  metrics: defaultdict[str, list[float]] = defaultdict(list)
  for row in rows:
    for key, value in row.items():
      if key not in {"seed", "command_vx", "command_vy", "command_wz"}:
        metrics[key].append(float(value))
  return {
      "episodes": len(rows),
      "means": {key: float(np.mean(values)) for key, values in metrics.items()},
  }


def _load_policy(env, checkpoint_path: str, device: str, train_config):
  """Recreate the RSL-RL actor/critic without a GPU-only training wrapper."""
  policy_config = train_config.policy.to_dict()
  policy_config.pop("class_name", None)
  obs_groups = train_config.get(
      "obs_groups", {"policy": ["state"], "critic": ["privileged_state"]}
  )
  if hasattr(obs_groups, "to_dict"):
    obs_groups = obs_groups.to_dict()
  obs = TensorDict(
      {
          key: torch.zeros((1, shape[0]))
          for key, shape in env.observation_size.items()
      },
      batch_size=[1],
  )
  model = ActorCritic(
      obs,
      obs_groups,
      env.action_size,
      actor_obs_normalization=train_config.empirical_normalization,
      critic_obs_normalization=train_config.empirical_normalization,
      **policy_config,
  ).to(device)
  checkpoint = torch.load(
      checkpoint_path, map_location=device, weights_only=False
  )
  model.load_state_dict(checkpoint["model_state_dict"])
  model.eval()

  def policy(observation: dict[str, torch.Tensor]) -> torch.Tensor:
    state = observation["state"].reshape(1, -1).to(device)
    actor_obs = TensorDict({"state": state}, batch_size=[1])
    return model.act_inference(actor_obs).squeeze(0)

  return policy


def _evaluate_episode(
    env,
    policy,
    command: np.ndarray,
    seed: int,
    device: str,
    max_steps: int | None,
) -> dict[str, float]:
  state = jax.jit(env.reset)(jax.random.PRNGKey(seed))
  step = jax.jit(env.step)
  squared_velocity_errors = []
  roll_pitch_errors = []
  height_errors = []
  action_rates = []
  energies = []
  inference_times = []
  episode_return = 0.0
  previous_action = np.zeros(env.action_size, dtype=np.float32)

  episode_steps = max_steps or env._config.episode_length
  for step_index in range(episode_steps):
    state.info["command"] = jp.asarray(command)
    obs_torch = wrapper_torch._jax_to_torch(state.obs["state"])
    if "cuda" in device:
      torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
      action_torch = torch.clip(policy({"state": obs_torch}), -1.0, 1.0)
    if "cuda" in device:
      torch.cuda.synchronize(device)
    inference_times.append((time.perf_counter() - start) * 1000.0)
    action = np.asarray(wrapper_torch._torch_to_jax(action_torch).flatten())
    state = step(state, jp.asarray(action))

    local_velocity = np.asarray(env.get_local_linvel(state.data))
    angular_velocity = np.asarray(env.get_gyro(state.data))
    actual_command = np.array(
        [local_velocity[0], local_velocity[1], angular_velocity[2]]
    )
    squared_velocity_errors.append(np.square(actual_command - command))
    gravity = np.asarray(env.get_gravity(state.data))
    roll_pitch_errors.append(float(np.linalg.norm(gravity[:2])))
    height_errors.append(abs(float(state.data.qpos[2]) - 0.46))
    action_rates.append(float(np.linalg.norm(action - previous_action)))
    leg_qvel = np.asarray(state.data.qvel)[np.asarray(env._leg_dof_ids)]
    leg_force = np.asarray(state.data.actuator_force)[
        np.asarray(env._leg_actuator_ids)
    ]
    energies.append(float(np.sum(np.abs(leg_qvel) * np.abs(leg_force))))
    previous_action = action
    episode_return += float(state.reward)
    if bool(state.done):
      break

  velocity_rmse = np.sqrt(np.mean(squared_velocity_errors, axis=0))
  return {
      "seed": float(seed),
      "command_vx": float(command[0]),
      "command_vy": float(command[1]),
      "command_wz": float(command[2]),
      "steps": float(step_index + 1),
      "fell": float(bool(state.done)),
      "return": episode_return,
      "rmse_vx": float(velocity_rmse[0]),
      "rmse_vy": float(velocity_rmse[1]),
      "rmse_wz": float(velocity_rmse[2]),
      "mean_roll_pitch_error": float(np.mean(roll_pitch_errors)),
      "mean_height_error": float(np.mean(height_errors)),
      "mean_action_rate": float(np.mean(action_rates)),
      "mean_energy": float(np.mean(energies)),
      "mean_inference_ms": float(np.mean(inference_times)),
  }


def main(argv) -> None:
  del argv
  if _CHECKPOINT.value is None:
    raise ValueError("--checkpoint is required")
  if _EPISODES.value < 1:
    raise ValueError("--episodes must be positive")
  if _MAX_STEPS.value is not None and _MAX_STEPS.value < 1:
    raise ValueError("--max_steps must be positive")
  commands = np.asarray(json.loads(_COMMANDS.value), dtype=np.float32)
  if commands.ndim != 2 or commands.shape[1] != 3:
    raise ValueError("commands must be a JSON list of [vx, vy, wz] triples")

  env_config, training_config, config_sources = load_checkpoint_configs(
      _ENV_NAME.value,
      _CHECKPOINT.value,
      registry.get_default_config,
      locomotion_params.rsl_rl_config,
  )
  env_config.impl = _IMPL.value
  env = registry.load(_ENV_NAME.value, config=env_config)
  policy = _load_policy(
      env, _CHECKPOINT.value, _DEVICE.value, training_config
  )
  rows = []
  for command_index, command in enumerate(commands):
    for episode in range(_EPISODES.value):
      seed = _SEED.value + command_index * _EPISODES.value + episode
      rows.append(
          _evaluate_episode(
              env,
              policy,
              command,
              seed,
              _DEVICE.value,
              _MAX_STEPS.value,
          )
      )

  output_path = Path(_OUTPUT.value).expanduser().resolve()
  output_path.parent.mkdir(parents=True, exist_ok=True)
  with output_path.open("w", newline="", encoding="utf-8") as output_file:
    writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  summary_path = output_path.with_suffix(".summary.json")
  summary = {
      "environment": _ENV_NAME.value,
      "checkpoint": str(Path(_CHECKPOINT.value).resolve()),
      "config_sources": config_sources,
      "commands": commands.tolist(),
      **_mean_summary(rows),
  }
  summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
  print(f"Evaluation written to {output_path}")
  print(f"Summary written to {summary_path}")


def run() -> None:
  app.run(main)


if __name__ == "__main__":
  run()
