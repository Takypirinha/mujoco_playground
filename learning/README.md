# Learning RL Agents

In this directory, we demonstrate learning RL agents from MuJoCo Playground environments using [Brax](https://github.com/google/brax) and [RSL-RL](https://github.com/leggedrobotics/rsl_rl). We provide two entrypoints from the command line: `python train_jax_ppo.py` and `python train_rsl_rl.py`.

For more detailed tutorials on using MuJoCo Playground for RL, see:

1. Intro. to the Playground with DM Control Suite [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google-deepmind/mujoco_playground/blob/main/learning/notebooks/dm_control_suite.ipynb)
2. Locomotion Environments [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google-deepmind/mujoco_playground/blob/main/learning/notebooks/locomotion.ipynb)
3. Manipulation Environments [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google-deepmind/mujoco_playground/blob/main/learning/notebooks/manipulation.ipynb)
4. Training CartPole from Vision [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google-deepmind/mujoco_playground/blob/main/learning/notebooks/training_vision_1.ipynb)
5. Robotic Manipulation from Vision [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google-deepmind/mujoco_playground/blob/main/learning/notebooks/training_vision_2.ipynb)

## Training with brax PPO

To train with brax PPO, you can use the `train_jax_ppo.py` script. This script uses the brax PPO algorithm to train an agent on a given environment.

```bash
python train_jax_ppo.py --env_name=CartpoleBalance
```

To train a vision-based policy using pixel observations:
```bash
python train_jax_ppo.py --env_name=CartpoleBalance --vision
```

Use `python train_jax_ppo.py --help` to see possible options and usage. Logs and checkpoints are saved in `logs` directory.

## Training with RSL-RL

To train with RSL-RL, you can use the `train_rsl_rl.py` script. This script uses the RSL-RL algorithm to train an agent on a given environment.

```bash
python train_rsl_rl.py --env_name=LeapCubeReorient
```

To render the behaviour from the resulting policy:
```bash
python learning/train_rsl_rl.py --env_name LeapCubeReorient --play_only --load_run_name <run_name>
```

where `run_name` is the name of the run you want to load (will be printed in the console when the training run is started).

By default, RSL-RL logs are stored under `~/mujoco_playground_runs`. The
directory and session budget can be configured without editing the preset:

```bash
train-rsl-ppo \
  --env_name=SpotArmFlatTerrainJoystick \
  --run_name=SpotArmFlatTerrainJoystick-finetune-seed1 \
  --log_root=/content/mujoco_playground_runs \
  --sync_root=/content/drive/MyDrive/mujoco_playground_runs \
  --max_iterations=1000 \
  --save_interval=50
```

`sync_root` is optional. When provided, every completed model checkpoint plus
the run configs and TensorBoard events are mirrored atomically to that root.
This is intended for preemptible notebook runtimes; high-frequency training
writes remain in `log_root`.

Spot checkpoints can be evaluated numerically without constructing the
GPU-only RSL-RL environment wrapper:

```bash
evaluate-rsl-ppo \
  --env_name=SpotArmFlatTerrainJoystick \
  --checkpoint=/path/to/model_3050.pt \
  --output=evaluation.csv \
  --episodes=5
```

The evaluator writes per-episode CSV metrics and a JSON summary. A persistent
Colab workflow is available in
[`notebooks/spot_rsl_rl_colab.ipynb`](notebooks/spot_rsl_rl_colab.ipynb). A
beginner-friendly Italian walkthrough is available in
[`notebooks/README.md`](notebooks/README.md).
