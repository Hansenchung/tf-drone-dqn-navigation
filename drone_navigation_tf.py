"""Train a small TensorFlow DQN to navigate a 2D drone through obstacles.

Install dependencies with: python -m pip install tensorflow numpy matplotlib
Train with: python drone_navigation_tf.py --mode train --episodes 600
Plot training curves with: python drone_navigation_tf.py --mode plot
Watch a trained policy with: python drone_navigation_tf.py --mode demo --model drone_dqn_best.keras

On Windows, if pip reports a path-length error, use a short-path environment:
python -m venv C:\\tf-drone-venv
C:\\tf-drone-venv\\Scripts\\python.exe -m pip install tensorflow numpy matplotlib
C:\\tf-drone-venv\\Scripts\\python.exe drone_navigation_tf.py --mode train
"""

import argparse
import json
import math
import random
from collections import deque
from pathlib import Path

import numpy as np


WORLD_LIMIT = 1.0
DRONE_RADIUS = 0.045
GOAL_RADIUS = 0.10
MAX_RANGE = 1.0
SENSOR_COUNT = 8
STATE_SIZE = 4 + SENSOR_COUNT
OBSTACLES = (
    (-0.35, -0.15, 0.18),
    (0.32, 0.28, 0.19),
    (-0.55, 0.55, 0.12),
    (0.58, -0.55, 0.12),
)

_directions = np.array(
    [
        (0.0, 0.0),
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 1.0),
        (0.0, -1.0),
        (math.sqrt(0.5), math.sqrt(0.5)),
        (math.sqrt(0.5), -math.sqrt(0.5)),
        (-math.sqrt(0.5), math.sqrt(0.5)),
        (-math.sqrt(0.5), -math.sqrt(0.5)),
    ],
    dtype=np.float32,
)


class DroneNavigationEnv:
    """Simple point-mass drone environment with circular obstacles and lidar."""

    def __init__(self, max_steps=350, seed=None):
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.obstacles = OBSTACLES
        self.position = np.zeros(2, dtype=np.float32)
        self.velocity = np.zeros(2, dtype=np.float32)
        self.goal = np.zeros(2, dtype=np.float32)
        self.steps = 0

    def reset(self):
        self.position = self._sample_clear_point()
        for _ in range(500):
            candidate = self._sample_clear_point()
            if np.linalg.norm(candidate - self.position) >= 1.1:
                self.goal = candidate
                break
        else:
            raise RuntimeError("Could not sample a separated start and goal.")

        self.velocity = np.zeros(2, dtype=np.float32)
        self.steps = 0
        return self._observation()

    def step(self, action):
        if not 0 <= int(action) < len(_directions):
            raise ValueError("Action must be an integer from 0 through 8.")

        previous_distance = float(np.linalg.norm(self.goal - self.position))
        thrust = _directions[int(action)]
        self.velocity = 0.97 * self.velocity + 0.75 * thrust * 0.1
        speed = float(np.linalg.norm(self.velocity))
        if speed > 0.8:
            self.velocity *= 0.8 / speed
        self.position += self.velocity * 0.1
        self.steps += 1

        obs = self._observation()
        new_distance = float(np.linalg.norm(self.goal - self.position))

        # Dense progress reward + small step/thrust cost
        reward = 8.0 * (previous_distance - new_distance)
        reward -= 0.02 + 0.004 * float(np.dot(thrust, thrust))

        # Velocity-to-goal alignment shaping to reduce overshoot and stalling
        current_speed = float(np.linalg.norm(self.velocity))
        if current_speed > 1e-5 and new_distance > 1e-6:
            vel_dir = self.velocity / current_speed
            goal_dir = (self.goal - self.position) / new_distance
            alignment = float(np.dot(vel_dir, goal_dir))
            reward += 0.015 * alignment

        # Soft clearance shaping when lidar rays get tight
        min_clearance = float(np.min(obs[4:]))
        clearance_threshold = 0.25
        if min_clearance < clearance_threshold:
            ratio = (clearance_threshold - min_clearance) / clearance_threshold
            reward -= 0.15 * (ratio * ratio)

        collided = self._collided()
        reached_goal = new_distance <= GOAL_RADIUS
        timed_out = self.steps >= self.max_steps
        done = collided or reached_goal or timed_out

        if collided:
            reward -= 100.0
        elif reached_goal:
            reward += 100.0

        info = {
            "collision": collided,
            "reached_goal": reached_goal,
            "timed_out": timed_out,
        }
        return obs, reward, done, info

    def _sample_clear_point(self):
        for _ in range(500):
            point = np.array(
                [
                    self.rng.uniform(-0.88, 0.88),
                    self.rng.uniform(-0.88, 0.88),
                ],
                dtype=np.float32,
            )
            if all(
                np.linalg.norm(point - np.array((x, y)))
                > radius + DRONE_RADIUS + 0.08
                for x, y, radius in self.obstacles
            ):
                return point
        raise RuntimeError("Could not sample a clear drone position.")

    def _collided(self):
        limit = WORLD_LIMIT - DRONE_RADIUS
        if np.any(np.abs(self.position) > limit):
            return True
        return any(
            np.linalg.norm(self.position - np.array((x, y)))
            <= radius + DRONE_RADIUS
            for x, y, radius in self.obstacles
        )

    def _observation(self):
        goal_delta = self.goal - self.position
        goal_distance = max(float(np.linalg.norm(goal_delta)), 1e-6)
        goal_direction = goal_delta / goal_distance
        sensors = [
            self._ray_distance(2.0 * math.pi * index / SENSOR_COUNT)
            for index in range(SENSOR_COUNT)
        ]
        return np.asarray(
            [
                goal_direction[0],
                goal_direction[1],
                min(goal_distance / (2.0 * math.sqrt(2.0)), 1.0),
                min(float(np.linalg.norm(self.velocity)) / 0.8, 1.0),
                *sensors,
            ],
            dtype=np.float32,
        )

    def _ray_distance(self, angle):
        direction = np.array((math.cos(angle), math.sin(angle)))
        distance = MAX_RANGE

        for axis in range(2):
            component = direction[axis]
            if component > 1e-8:
                distance = min(
                    distance, (WORLD_LIMIT - DRONE_RADIUS - self.position[axis]) / component
                )
            elif component < -1e-8:
                distance = min(
                    distance, (-WORLD_LIMIT + DRONE_RADIUS - self.position[axis]) / component
                )

        for x, y, radius in self.obstacles:
            offset = np.array((x, y)) - self.position
            projection = float(np.dot(offset, direction))
            perpendicular_sq = float(np.dot(offset, offset)) - projection * projection
            expanded_radius = radius + DRONE_RADIUS
            discriminant = expanded_radius * expanded_radius - perpendicular_sq
            if discriminant < 0:
                continue
            entry = projection - math.sqrt(discriminant)
            if entry < 0:
                entry = projection + math.sqrt(discriminant)
            if 0 <= entry < distance:
                distance = entry

        return float(np.clip(distance / MAX_RANGE, 0.0, 1.0))


class DQNAgent:
    def __init__(
        self,
        model_path=None,
        learning_rate=0.001,
        gamma=0.98,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.992,
        replay_capacity=50000,
        batch_size=64,
        warmup_steps=500,
    ):
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError(
                "TensorFlow could not be imported (it may be missing or incomplete). "
                "Repair the installation with: "
                "python -m pip install --upgrade --force-reinstall tensorflow. "
                "If pip reports a Windows path-length error, use a short-path venv "
                "such as C:\\tf-drone-venv."
            ) from exc

        self.tf = tf
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.warmup_steps = warmup_steps
        self.memory = deque(maxlen=replay_capacity)

        if model_path and Path(model_path).is_file():
            self.model = tf.keras.models.load_model(model_path)
        else:
            self.model = self._build_model(learning_rate)
        self.target_model = self._build_model(learning_rate)
        self.target_model.set_weights(self.model.get_weights())

    @staticmethod
    def _build_model(learning_rate):
        import tensorflow as tf

        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(STATE_SIZE,)),
                tf.keras.layers.Dense(128, activation="relu"),
                tf.keras.layers.Dense(128, activation="relu"),
                tf.keras.layers.Dense(len(_directions)),
            ]
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss=tf.keras.losses.Huber(),
        )
        return model

    def choose_action(self, state, explore=True):
        if explore and random.random() < self.epsilon:
            return random.randrange(len(_directions))
        q_values = self.model(np.asarray(state)[None, :], training=False)
        return int(self.tf.argmax(q_values[0]).numpy())

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_step(self):
        if len(self.memory) < max(self.batch_size, self.warmup_steps):
            return None

        batch = random.sample(self.memory, self.batch_size)
        states = np.asarray([item[0] for item in batch], dtype=np.float32)
        actions = np.asarray([item[1] for item in batch], dtype=np.int32)
        rewards = np.asarray([item[2] for item in batch], dtype=np.float32)
        next_states = np.asarray([item[3] for item in batch], dtype=np.float32)
        dones = np.asarray([item[4] for item in batch], dtype=np.float32)

        targets = self.model(states, training=False).numpy()
        next_actions = self.tf.argmax(
            self.model(next_states, training=False), axis=1
        ).numpy()
        next_q_values = self.target_model(next_states, training=False).numpy()
        rows = np.arange(self.batch_size)
        targets[rows, actions] = rewards + (
            1.0 - dones
        ) * self.gamma * next_q_values[rows, next_actions]
        loss = self.model.train_on_batch(states, targets)
        return float(np.asarray(loss))

    def decay_exploration(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def sync_target(self):
        self.target_model.set_weights(self.model.get_weights())


def _save_model(model, target_path):
    path = Path(target_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return path


def _save_history(history, history_path):
    path = Path(history_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return path


def evaluate_greedy(agent, eval_episodes, max_steps, seed):
    """Run deterministic greedy episodes on a fixed-seed evaluation environment."""
    eval_env = DroneNavigationEnv(max_steps=max_steps, seed=seed)
    goals = 0
    collisions = 0
    timeouts = 0
    rewards = []

    for _ in range(eval_episodes):
        state = eval_env.reset()
        episode_reward = 0.0
        result = {}
        for _ in range(max_steps):
            action = agent.choose_action(state, explore=False)
            state, reward, done, result = eval_env.step(action)
            episode_reward += reward
            if done:
                break
        if result.get("reached_goal"):
            goals += 1
        elif result.get("collision"):
            collisions += 1
        else:
            timeouts += 1
        rewards.append(episode_reward)

    return {
        "goal_rate": goals / eval_episodes,
        "collision_rate": collisions / eval_episodes,
        "timeout_rate": timeouts / eval_episodes,
        "avg_reward": float(np.mean(rewards)),
        "episodes": eval_episodes,
    }


def evaluate_multi_seed(checkpoint_path, seeds, eval_episodes, max_steps):
    """Evaluate a saved checkpoint across multiple seeds and aggregate outcomes."""
    eval_agent = DQNAgent(model_path=checkpoint_path)
    total_episodes = 0
    total_goals = 0
    total_collisions = 0
    total_timeouts = 0
    all_rewards = []
    per_seed = []

    for seed in seeds:
        metrics = evaluate_greedy(
            agent=eval_agent,
            eval_episodes=eval_episodes,
            max_steps=max_steps,
            seed=seed,
        )
        ep_count = metrics["episodes"]
        total_episodes += ep_count
        total_goals += round(metrics["goal_rate"] * ep_count)
        total_collisions += round(metrics["collision_rate"] * ep_count)
        total_timeouts += round(metrics["timeout_rate"] * ep_count)
        all_rewards.append(metrics["avg_reward"])
        per_seed.append((seed, metrics))

    return {
        "total_episodes": total_episodes,
        "goal_rate": total_goals / total_episodes,
        "collision_rate": total_collisions / total_episodes,
        "timeout_rate": total_timeouts / total_episodes,
        "avg_reward": float(np.mean(all_rewards)),
        "per_seed": per_seed,
    }


def train(args):
    env = DroneNavigationEnv(max_steps=args.max_steps, seed=args.seed)
    agent = DQNAgent(
        model_path=args.model if Path(args.model).is_file() else None,
        epsilon_decay=args.epsilon_decay,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
    )
    recent_goals = deque(maxlen=args.success_window)
    best_eval_success = -1.0
    best_eval_reward = float("-inf")
    best_episode = 0
    best_model_path = Path(args.best_model)
    eval_seed = args.seed + 10000
    total_steps = 0

    history = {
        "episodes": [],
        "episode_rewards": [],
        "train_rolling_goal_rate": [],
        "epsilon": [],
        "eval_episodes": [],
        "eval_goal_rate": [],
        "eval_reward": [],
        "success_window": args.success_window,
    }

    for episode in range(1, args.episodes + 1):
        state = env.reset()
        episode_reward = 0.0
        result = {}

        for _ in range(args.max_steps):
            action = agent.choose_action(state)
            next_state, reward, done, result = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            agent.train_step()
            state = next_state
            episode_reward += reward
            total_steps += 1

            if total_steps % args.target_update == 0:
                agent.sync_target()
            if done:
                break

        agent.decay_exploration()
        reached_goal = bool(result.get("reached_goal", False))
        recent_goals.append(1.0 if reached_goal else 0.0)
        rolling_success = float(np.mean(recent_goals))

        history["episodes"].append(episode)
        history["episode_rewards"].append(float(episode_reward))
        history["train_rolling_goal_rate"].append(rolling_success)
        history["epsilon"].append(float(agent.epsilon))

        eval_msg = ""
        if episode % args.eval_interval == 0 or episode == args.episodes:
            eval_metrics = evaluate_greedy(
                agent=agent,
                eval_episodes=args.eval_episodes,
                max_steps=args.max_steps,
                seed=eval_seed,
            )
            eval_success = eval_metrics["goal_rate"]
            eval_reward = eval_metrics["avg_reward"]
            history["eval_episodes"].append(episode)
            history["eval_goal_rate"].append(float(eval_success))
            history["eval_reward"].append(float(eval_reward))

            is_better = (eval_success > best_eval_success) or (
                math.isclose(eval_success, best_eval_success)
                and eval_reward > best_eval_reward
            )
            saved_tag = ""
            if is_better:
                best_eval_success = eval_success
                best_eval_reward = eval_reward
                best_episode = episode
                _save_model(agent.model, best_model_path)
                saved_tag = " [NEW BEST]"
            eval_msg = (
                " | eval_success@{}={:.1f}% | eval_reward={:.1f}{}".format(
                    args.eval_episodes,
                    eval_success * 100.0,
                    eval_reward,
                    saved_tag,
                )
            )

        if episode == 1 or episode % 10 == 0 or eval_msg:
            status = "goal" if reached_goal else (
                "collision" if result.get("collision") else "timeout"
            )
            print(
                "Episode {}/{} | reward={:.1f} | outcome={} | "
                "train_success@{}={:.1f}% | epsilon={:.3f}{}".format(
                    episode,
                    args.episodes,
                    episode_reward,
                    status,
                    len(recent_goals),
                    rolling_success * 100.0,
                    agent.epsilon,
                    eval_msg,
                )
            )

    final_model_path = _save_model(agent.model, args.model)
    saved_history_path = _save_history(history, args.history_file)
    print("Saved final model to {}".format(final_model_path))
    print("Saved training history to {}".format(saved_history_path))
    if best_episode > 0:
        print(
            "Saved best checkpoint to {} (ep {}, greedy {}-ep goal rate={:.1f}%, avg reward={:.1f})".format(
                best_model_path,
                best_episode,
                args.eval_episodes,
                best_eval_success * 100.0,
                best_eval_reward,
            )
        )
    else:
        _save_model(agent.model, best_model_path)
        print("Saved fallback checkpoint to {}".format(best_model_path))

    eval_seeds = [args.seed + 20000 + offset for offset in range(args.eval_seeds)]
    summary = evaluate_multi_seed(
        checkpoint_path=best_model_path,
        seeds=eval_seeds,
        eval_episodes=args.eval_episodes,
        max_steps=args.max_steps,
    )
    print(
        "Best model multi-seed eval ({} seeds x {} eps = {} eps) | "
        "goal={:.1f}% | collision={:.1f}% | timeout={:.1f}% | avg_reward={:.1f}".format(
            args.eval_seeds,
            args.eval_episodes,
            summary["total_episodes"],
            summary["goal_rate"] * 100.0,
            summary["collision_rate"] * 100.0,
            summary["timeout_rate"] * 100.0,
            summary["avg_reward"],
        )
    )
    for seed_val, seed_metrics in summary["per_seed"]:
        print(
            "  seed={} | goal={:.1f}% | collision={:.1f}% | timeout={:.1f}% | avg_reward={:.1f}".format(
                seed_val,
                seed_metrics["goal_rate"] * 100.0,
                seed_metrics["collision_rate"] * 100.0,
                seed_metrics["timeout_rate"] * 100.0,
                seed_metrics["avg_reward"],
            )
        )


def plot_training(args):
    import matplotlib.pyplot as plt

    history_path = Path(args.history_file)
    if not history_path.is_file():
        raise FileNotFoundError(
            "Training history not found at {}. Train first with --mode train.".format(
                history_path
            )
        )

    history = json.loads(history_path.read_text(encoding="utf-8"))
    episodes = history.get("episodes", [])
    rewards = np.asarray(history.get("episode_rewards", []), dtype=np.float32)
    rolling_goals = (
        np.asarray(history.get("train_rolling_goal_rate", []), dtype=np.float32) * 100.0
    )
    eval_episodes = history.get("eval_episodes", [])
    eval_goals = np.asarray(history.get("eval_goal_rate", []), dtype=np.float32) * 100.0
    window = int(history.get("success_window", args.success_window))

    if not episodes:
        raise ValueError("Training history file is empty: {}".format(history_path))

    figure, (ax_reward, ax_goal) = plt.subplots(2, 1, figsize=(8.5, 6.5), sharex=True)

    # Top panel: raw episode reward + smoothed moving average
    ax_reward.plot(episodes, rewards, color="steelblue", alpha=0.35, label="Episode reward")
    smooth_window = min(len(rewards), max(1, window))
    if len(rewards) >= 2:
        kernel = np.ones(smooth_window, dtype=np.float32) / smooth_window
        smoothed = np.convolve(rewards, kernel, mode="valid")
        smooth_x = episodes[smooth_window - 1 :]
        ax_reward.plot(
            smooth_x,
            smoothed,
            color="navy",
            linewidth=2.0,
            label="Reward MA ({})".format(smooth_window),
        )
    ax_reward.set_ylabel("Reward")
    ax_reward.set_title("Drone DQN Training Progress")
    ax_reward.grid(alpha=0.25)
    ax_reward.legend(loc="best")

    # Bottom panel: rolling train goal rate + deterministic greedy eval goal rate
    ax_goal.plot(
        episodes,
        rolling_goals,
        color="darkorange",
        linewidth=1.8,
        label="Train rolling goal rate ({} ep)".format(window),
    )
    if eval_episodes:
        ax_goal.plot(
            eval_episodes,
            eval_goals,
            marker="o",
            color="seagreen",
            linewidth=2.0,
            label="Greedy eval goal rate",
        )
    ax_goal.set_ylim(-2.0, 105.0)
    ax_goal.set_xlabel("Episode")
    ax_goal.set_ylabel("Goal Rate (%)")
    ax_goal.grid(alpha=0.25)
    ax_goal.legend(loc="best")

    figure.tight_layout()
    if args.plot_output:
        out_path = Path(args.plot_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(out_path, dpi=150)
        print("Saved training plot to {}".format(out_path))
    plt.show()


def demo(args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Circle

    model_path = Path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(
            "Model not found at {}. Train it first with --mode train.".format(model_path)
        )

    env = DroneNavigationEnv(max_steps=args.max_steps, seed=args.seed)
    agent = DQNAgent(model_path=model_path)
    state = env.reset()
    figure, axis = plt.subplots(figsize=(7, 7))
    axis.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal", title="TensorFlow drone navigation")
    axis.grid(alpha=0.2)
    for x, y, radius in env.obstacles:
        axis.add_patch(Circle((x, y), radius, color="dimgray"))
    axis.add_patch(Circle(env.goal, GOAL_RADIUS, color="green", alpha=0.5))
    drone = Circle(env.position, DRONE_RADIUS, color="royalblue")
    axis.add_patch(drone)
    status_text = axis.text(-0.95, 0.92, "", fontsize=10)
    finished = False

    def update(_frame):
        nonlocal state, finished
        if not finished:
            action = agent.choose_action(state, explore=False)
            state, _, finished, result = env.step(action)
            drone.center = tuple(env.position)
            status_text.set_text(
                "Goal reached" if result["reached_goal"] else (
                    "Collision" if result["collision"] else "Navigating"
                )
            )
            if result["reached_goal"] or result["collision"]:
                print(status_text.get_text())
        return drone, status_text

    animation = FuncAnimation(
        figure, update, interval=50, blit=True, cache_frame_data=False
    )
    figure._drone_animation = animation
    plt.show()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "demo", "plot"), default="train")
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--max-steps", type=int, default=350)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--target-update", type=int, default=250)
    parser.add_argument("--epsilon-decay", type=float, default=0.992)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--success-window", type=int, default=50)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--eval-seeds", type=int, default=5)
    parser.add_argument("--model", default="drone_dqn.keras")
    parser.add_argument("--best-model", default="drone_dqn_best.keras")
    parser.add_argument("--history-file", default="drone_dqn_history.json")
    parser.add_argument("--plot-output", default="drone_dqn_training.png")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.episodes < 1 or args.max_steps < 1 or args.batch_size < 1:
        parser.error("--episodes, --max-steps, and --batch-size must be positive.")
    if args.target_update < 1 or not 0 < args.epsilon_decay <= 1:
        parser.error("--target-update must be positive and --epsilon-decay in (0, 1].")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be non-negative.")
    if (
        args.success_window < 1
        or args.eval_interval < 1
        or args.eval_episodes < 1
        or args.eval_seeds < 1
    ):
        parser.error(
            "--success-window, --eval-interval, --eval-episodes, and --eval-seeds must be positive."
        )
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.mode == "train":
        train(arguments)
    elif arguments.mode == "plot":
        plot_training(arguments)
    else:
        demo(arguments)