# 2D Drone Navigation with TensorFlow DQN

2D drone obstacle avoidance and goal navigation using a TensorFlow DQN agent, 8-ray simulated lidar, greedy checkpointing, multi-seed evaluation, and training plots.

## Overview

`drone_navigation_tf.py` is a self-contained reinforcement learning script built with TensorFlow/Keras, NumPy, and Matplotlib:

- **Environment (`DroneNavigationEnv`):**
  - Simulates a point-mass 2D drone inside a `[-1.0, 1.0]` arena with four circular obstacles (`OBSTACLES`), velocity damping (`0.97`), and a speed cap (`0.8`).
  - Supports 9 discrete thrust actions: stay plus 4 cardinal and 4 diagonal directions.
  - Exposes a 12-value state observation: normalized goal direction (`dx, dy`), normalized goal distance, normalized speed, and 8 evenly spaced lidar ray clearances (`MAX_RANGE = 1.0`).
  - Shapes rewards with dense goal-distance progress (`8.0 * delta_distance`), per-step and thrust costs, velocity-to-goal alignment bonuses, soft lidar clearance penalties when minimum clearance falls below `0.25`, and `+100.0` / `-100.0` terminal rewards for reaching the goal or colliding.
- **Agent (`DQNAgent`):**
  - Uses a two-hidden-layer Keras neural network (`128 -> 128 -> 9`) trained with Adam and Huber loss.
  - Combines experience replay (`deque`), target network weight syncing (`--target-update`), replay warmup (`--warmup-steps`), and decaying epsilon-greedy exploration (`--epsilon-decay`).
- **Evaluation, Checkpointing & Plotting:**
  - Tracks a rolling training goal success rate over `--success-window` episodes.
  - Runs deterministic greedy evaluation episodes (`explore=False`) every `--eval-interval` episodes on a fixed evaluation seed (`seed + 10000`) to select and save the best checkpoint (`--best-model`).
  - Saves both the final model (`--model`) and training history (`--history-file`) at the end of training, then evaluates the saved best checkpoint across `--eval-seeds` seeds reporting overall goal, collision, and timeout rates.
  - Supports plotting reward and goal-rate curves via `--mode plot` and animating a greedy rollout via `--mode demo`.

## Installation

```bash
python -m pip install -r requirements.txt
```

Or install the packages directly:

```bash
python -m pip install tensorflow numpy matplotlib
```

On Windows, if `pip` hits a path-length error, create a short-path virtual environment:

```bash
python -m venv C:\tf-drone-venv
C:\tf-drone-venv\Scripts\python.exe -m pip install tensorflow numpy matplotlib
C:\tf-drone-venv\Scripts\python.exe drone_navigation_tf.py --mode train
```

## Usage

### 1. Train the DQN

```bash
python drone_navigation_tf.py --mode train --episodes 600
```

This saves:
- Final model weights to `drone_dqn.keras`
- Best greedy checkpoint to `drone_dqn_best.keras`
- Training metrics history to `drone_dqn_history.json`
- A post-training multi-seed evaluation summary in the console

### 2. Plot Training Progress

```bash
python drone_navigation_tf.py --mode plot
```

Generates a two-panel figure showing episode rewards (with moving average) and rolling training goal rate alongside greedy evaluation goal rate, saving it to `drone_dqn_training.png` by default.

### 3. Watch a Trained Policy (`demo`)

```bash
python drone_navigation_tf.py --mode demo --model drone_dqn_best.keras
```

Opens a real-time `matplotlib` animation showing the drone (blue), goal zone (green), and obstacles (gray) under greedy action selection (`explore=False`).

## CLI Options

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--mode` | `train`, `demo`, `plot` | `train` | Execution mode: train the DQN, animate a rollout, or plot training history |
| `--episodes` | `int` | `600` | Total number of training episodes (must be `>= 1`) |
| `--max-steps` | `int` | `350` | Maximum environment steps per episode (must be `>= 1`) |
| `--batch-size` | `int` | `64` | Number of transitions sampled per training step (must be `>= 1`) |
| `--target-update` | `int` | `250` | Environment steps between target network weight synchronizations (must be `>= 1`) |
| `--epsilon-decay` | `float` | `0.992` | Multiplicative per-episode decay applied to `epsilon` down to `0.05` (must be in `(0, 1]`) |
| `--warmup-steps` | `int` | `500` | Minimum replay buffer size before gradient updates begin (must be `>= 0`) |
| `--success-window` | `int` | `50` | Rolling episode window for training goal success rate and reward moving average (must be `>= 1`) |
| `--eval-interval` | `int` | `25` | Episode interval at which deterministic greedy evaluations are run (must be `>= 1`) |
| `--eval-episodes` | `int` | `20` | Number of episodes per greedy evaluation check and per multi-seed evaluation seed (must be `>= 1`) |
| `--eval-seeds` | `int` | `5` | Number of evaluation seeds (`seed + 20000 + offset`) used in the final checkpoint audit (must be `>= 1`) |
| `--model` | `str` | `drone_dqn.keras` | Path to save/load the final model (also resumed from if already present during `train`) |
| `--best-model` | `str` | `drone_dqn_best.keras` | Path to save the highest-scoring greedy evaluation checkpoint |
| `--history-file` | `str` | `drone_dqn_history.json` | JSON file path for saving and loading training reward and goal-rate history |
| `--plot-output` | `str` | `drone_dqn_training.png` | Output image path saved during `--mode plot` |
| `--seed` | `int` | `7` | Base seed for training and evaluation environments |

## Project Structure

```text
.
├── drone_navigation_tf.py   # Environment, DQN agent, training/eval loop, plotting, and demo
├── requirements.txt         # Python dependencies
├── .gitignore               # Ignores checkpoints, logs, plots, and virtual environments
└── README.md                # Project documentation
```