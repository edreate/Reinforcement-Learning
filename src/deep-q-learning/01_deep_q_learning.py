"""Deep Q-Learning (DQN) and Double DQN on Lunar Lander with discrete actions.

One setting switches between the algorithms:

uv run python src/deep-q-learning/01_deep_q_learning.py
uv run python src/deep-q-learning/01_deep_q_learning.py --algorithm double_dqn
"""

import argparse
import math
import random
import sys
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from numpy.typing import NDArray

sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils.model_saver import save_lunar_model_onnx, save_model_pytorch
from utils.plot_rl_results import plot_training_statistics

REPOSITORY_FOLDER = Path(__file__).resolve().parents[2]

Algorithm = Literal["dqn", "double_dqn"]


@dataclass
class Transition:
    """A single experience step in the environment."""

    state: NDArray[np.float32]
    action: int
    next_state: NDArray[np.float32] | None
    reward: float
    done: bool


class ReplayBuffer:
    """Fixed-size buffer to store and sample transitions for experience replay."""

    def __init__(self, capacity: int):
        """Initialize the buffer with a maximum capacity."""
        self.memory: deque[Transition] = deque(maxlen=capacity)

    def push(self, transition: Transition) -> None:
        """Store a new transition in the buffer."""
        self.memory.append(transition)

    def sample(self, batch_size: int) -> list[Transition]:
        """Randomly sample a batch of transitions."""
        return random.sample(self.memory, batch_size)

    def __len__(self) -> int:
        """Return the number of stored transitions."""
        return len(self.memory)


class QNetwork(nn.Module):
    """
    Simple MLP that maps a state vector to Q-values for each discrete action.

    Args:
        n_obs: state dimension
        n_actions: number of discrete actions
        hidden_sizes: tuple with hidden layer sizes
    """

    def __init__(
        self, n_obs: int, n_actions: int, hidden_sizes: tuple[int, int] = (256, 256)
    ) -> None:
        super().__init__()
        h1, h2 = hidden_sizes
        self.net = nn.Sequential(
            nn.Linear(n_obs, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def soft_update(target_net: nn.Module, online_net: nn.Module, tau: float) -> None:
    """Polyak averaging."""
    for p_t, p in zip(target_net.parameters(), online_net.parameters(), strict=False):
        p_t.data.lerp_(p.data, tau)


class EpsilonScheduler:
    """Exponential decay schedule."""

    def __init__(self, eps_start: float, eps_end: float, decay: int) -> None:
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.decay = decay
        self.time_step = 0  # step counter

    def step(self) -> float:
        eps = self.eps_end + (self.eps_start - self.eps_end) * math.exp(
            -self.time_step / self.decay
        )
        self.time_step += 1
        return eps


def select_action_epsilon_greedy(
    q_net: nn.Module,
    state_np: NDArray[np.float32],
    n_actions: int,
    eps: float,
    device: torch.device,
) -> int:
    """Choose an action using epsilon-greedy.

    Args:
        q_net:   policy network
        state_np: 1D state array (n_obs,)
        n_actions: discrete action count
        eps: exploration rate
        device: torch device for model forward
    Returns:
        action (int)
    """

    # Exploration: Take random action
    if random.random() < eps:
        return random.randrange(n_actions)

    # Exploitation: Choose best action
    state_t = torch.as_tensor(state_np, dtype=torch.float32, device=device).unsqueeze(
        0
    )  # (1, n_obs)
    with torch.inference_mode():
        q_values = q_net(state_t)  # (1, n_actions)
        action = int(torch.argmax(q_values, dim=1).item())
    return action


# The settings of 01_deep_q_learning.ipynb, with two changes:
# - total_episodes is 500 there. We doubled it, because with 500 episodes one of our
#   three training seeds stayed below a mean reward of 200.
# - eval_episodes is 5 there, too few for a reliable average.
# Double DQN uses the same settings.
@dataclass
class DQNTrainingConfig:
    seed: int = 42
    algorithm: Algorithm = "dqn"
    total_episodes: int = 1000
    replay_buffer_capacity: int = 100_000
    batch_size: int = 128
    gamma: float = 0.99
    learning_rate: float = 1e-4
    tau: float = 5e-3
    eps_start: float = 0.9
    eps_end: float = 0.05
    eps_decay: int = 10000
    grad_clip_norm: float | None = 10.0  # set None to disable
    eval_episodes: int = 100
    max_steps_per_episode: int = 1000


def compute_td_targets(
    online_q_net: nn.Module,
    target_q_net: nn.Module,
    non_final_next_states: torch.Tensor,
    non_final_mask: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    algorithm: Algorithm,
) -> torch.Tensor:
    """Compute one-step TD targets (no gradients through either network).

    DQN:        the target network chooses the next action and gives its value.
    Double DQN: the online network chooses it, the target network gives its value.

    Shapes:
        rewards:   (B,)
        dones:     (B,) in {0,1}
        returns:   (B,)
    """
    batch_size = rewards.shape[0]
    next_state_values = torch.zeros(batch_size, device=rewards.device)

    if non_final_next_states.numel() > 0:
        with torch.inference_mode():
            next_q = target_q_net(non_final_next_states)  # (num_non_final, n_actions)
            choosing_q = (
                online_q_net(non_final_next_states)
                if algorithm == "double_dqn"
                else next_q
            )
            next_actions = choosing_q.argmax(dim=1, keepdim=True)  # (num_non_final, 1)
            next_state_values[non_final_mask] = next_q.gather(1, next_actions).squeeze(1)

    targets = rewards + gamma * (1.0 - dones) * next_state_values
    return targets  # (B,)


def dqn_loss(
    online_q_net: nn.Module,
    states: torch.Tensor,
    actions: torch.Tensor,
    targets: torch.Tensor,
    criterion: nn.Module,
) -> torch.Tensor:
    """Compute Smooth L1 (Huber) loss on TD errors.

    Shapes:
        states:   (B, n_obs)
        actions:  (B, 1) int64
        targets:  (B,)
        returns:  scalar loss
    """
    q_values = online_q_net(states)  # (B, n_actions)
    q_sa = q_values.gather(1, actions).squeeze(1)  # (B,)
    return criterion(q_sa, targets)


def sample_replay_buffer_for_training(
    replay_buffer: ReplayBuffer, training_config: DQNTrainingConfig, device: torch.device
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """
    Sample a batch from `replay_buffer` and convert to tensors for DQN training.

    Returns:
        states_t                 : (B, *state_shape) float32
        actions_t                : (B, 1) long
        rewards_t                : (B,) float32
        non_final_next_states_t  : (N, *state_shape) float32  [N <= B]
        non_final_mask           : (B,) bool
        dones_t                  : (B,) float32  (1.0 if done else 0.0)
    """
    batch: Iterable[Transition] = replay_buffer.sample(training_config.batch_size)

    # Unzip individual transition arrays
    states, actions, next_states, rewards, dones = zip(
        *[
            (
                transition.state,
                transition.action,
                transition.next_state,
                transition.reward,
                transition.done,
            )
            for transition in batch
        ],
        strict=False,
    )

    # Core tensors
    states_t = torch.as_tensor(np.stack(states), dtype=torch.float32, device=device)
    actions_t = torch.as_tensor(actions, dtype=torch.long, device=device).unsqueeze(1)
    rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=device)
    dones_t = torch.as_tensor(dones, dtype=torch.float32, device=device)

    # Mask and pack only non-final next states
    non_final_mask = torch.as_tensor(
        [ns is not None for ns in next_states], dtype=torch.bool, device=device
    )

    if non_final_mask.any().item():
        non_final_next_states_t = torch.as_tensor(
            np.stack([ns for ns in next_states if ns is not None]),
            dtype=torch.float32,
            device=device,
        )
    else:
        # Safe placeholder (will not be indexed when mask is all False)
        state_dim = states_t.shape[1:]
        non_final_next_states_t = torch.empty(
            (0, *state_dim), dtype=torch.float32, device=device
        )

    return (
        states_t,
        actions_t,
        rewards_t,
        non_final_next_states_t,
        non_final_mask,
        dones_t,
    )


def optimize_dqn_step(
    *,
    replay_buffer: ReplayBuffer,
    online_q: nn.Module,
    target_q: nn.Module,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    training_config: DQNTrainingConfig,
    device: torch.device,
) -> float | None:
    """
    One gradient step on a minibatch from replay.

    Pipeline:
        - sample (B transitions) -> tensors on device
        - compute targets y_t (Double DQN also needs the online network here)
        - compute loss Huber(Q_theta - y)
        - backprop, (optionally) clip grads, optimizer step
        - soft-update target by tau

    Returns:
        loss value (float) or None if not enough data.
    """
    if len(replay_buffer) < training_config.batch_size:
        return None

    states, actions, rewards, non_final_next_states, non_final_mask, dones = (
        sample_replay_buffer_for_training(
            replay_buffer=replay_buffer, training_config=training_config, device=device
        )
    )

    targets = compute_td_targets(
        online_q_net=online_q,
        target_q_net=target_q,
        non_final_next_states=non_final_next_states,
        non_final_mask=non_final_mask,
        rewards=rewards,
        dones=dones,
        gamma=training_config.gamma,
        algorithm=training_config.algorithm,
    )

    loss = dqn_loss(
        online_q_net=online_q,
        states=states,
        actions=actions,
        targets=targets,
        criterion=criterion,
    )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    if training_config.grad_clip_norm is not None:
        nn.utils.clip_grad_norm_(
            online_q.parameters(), max_norm=training_config.grad_clip_norm
        )

    optimizer.step()
    soft_update(target_q, online_q, training_config.tau)

    return float(loss.item())


def train_dqn(
    *,
    training_config: DQNTrainingConfig,
    device: torch.device,
    env: gym.Env,
    replay_buffer: ReplayBuffer,
    online_q: nn.Module,
    target_q: nn.Module,
    n_actions: int,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    eps_scheduler: EpsilonScheduler,
) -> tuple[list[float], list[int]]:
    """Train both networks in place.

    Returns the reward and length of every episode.
    """
    episode_rewards: list[float] = []
    episode_lengths: list[int] = []

    total_steps = 0

    for episode in range(training_config.total_episodes):
        # Later resets continue from the seed of the first one
        state, _ = env.reset(seed=training_config.seed if episode == 0 else None)
        episode_reward, episode_length = 0.0, 0

        for _ in range(training_config.max_steps_per_episode):
            eps = eps_scheduler.step()
            action = select_action_epsilon_greedy(
                q_net=online_q,
                state_np=np.asarray(state, dtype=np.float32),
                n_actions=n_actions,
                eps=eps,
                device=device,
            )

            next_state, reward, terminated, truncated, _ = env.step(action)
            # A landing or crash and the time limit both count as the end, as in the
            # notebook: no future reward is added to either one's target.
            done = bool(terminated or truncated)

            transition = Transition(
                state=np.asarray(state, dtype=np.float32),
                action=int(action),
                reward=float(reward),
                next_state=(
                    np.asarray(next_state, dtype=np.float32) if not done else None
                ),
                done=done,
            )

            # Store transition in replay buffer
            replay_buffer.push(transition=transition)

            optimize_dqn_step(
                replay_buffer=replay_buffer,
                online_q=online_q,
                target_q=target_q,
                optimizer=optimizer,
                criterion=criterion,
                training_config=training_config,
                device=device,
            )

            episode_reward += float(reward)
            state = next_state
            episode_length += 1
            total_steps += 1

            if done:
                break

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        if (episode + 1) % 50 == 0 or episode == 0:
            avg_r = np.mean(episode_rewards[-25:])
            print(
                f"[Episode {episode + 1:4d}]  steps={total_steps:7d}  "
                f"len={episode_length:4d}  reward={episode_reward:8.2f}  "
                f"avg25={avg_r:8.2f}"
            )

    return episode_rewards, episode_lengths


@torch.no_grad()
def evaluate_policy(
    q_net: nn.Module,
    training_config: DQNTrainingConfig,
    device: torch.device,
) -> float:
    """
    Run a few evaluation episodes with greedy actions (ε=0).
    Returns mean return.
    """
    # A separate environment, with seeds that training did not use
    eval_env = gym.make("LunarLander-v3", continuous=False)
    total_reward = 0.0

    for episode in range(training_config.eval_episodes):
        state, _ = eval_env.reset(seed=training_config.seed + 10_000 + episode)
        episode_reward = 0.0
        for _ in range(training_config.max_steps_per_episode):
            s = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            q = q_net(s)
            action = int(torch.argmax(q, dim=1).item())
            state, reward, terminated, truncated, _ = eval_env.step(action)
            episode_reward += float(reward)
            if terminated or truncated:
                break
        total_reward += episode_reward

    eval_env.close()
    average_reward = total_reward / training_config.eval_episodes
    print(
        f"[Eval] mean reward over {training_config.eval_episodes} "
        f"episodes: {average_reward:.2f}"
    )
    return average_reward


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed", type=int, default=DQNTrainingConfig.seed)
    parser.add_argument(
        "--algorithm", choices=get_args(Algorithm), default=DQNTrainingConfig.algorithm
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    training_config = DQNTrainingConfig(
        seed=arguments.seed, algorithm=arguments.algorithm
    )

    # PyTorch draws the initial weights. `random` draws the batches and random actions.
    # The environment gets its seed at its first reset, in the training function.
    torch.manual_seed(training_config.seed)
    random.seed(training_config.seed)

    # With networks this small, moving data to a Mac's GPU (MPS) costs more time than the
    # GPU saves, so a Mac trains on its CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device: ", device)

    # Initialize environment (discrete actions)
    env = gym.make("LunarLander-v3", continuous=False)
    n_actions = int(env.action_space.n)
    n_observations = env.observation_space.shape[0]
    print(f"Number of possible actions: {n_actions}")
    print(f"Number of state observations: {n_observations}")

    # Neural Networks
    online_q = QNetwork(n_observations, n_actions).to(device)
    target_q = QNetwork(n_observations, n_actions).to(device)

    # before starting to train start with exact same parameters/weights
    target_q.load_state_dict(online_q.state_dict())

    # Replay Buffer
    replay_buffer = ReplayBuffer(training_config.replay_buffer_capacity)

    # Loss Function: Huber Loss
    criterion = nn.SmoothL1Loss()

    # Optimizer
    optimizer = optim.AdamW(
        online_q.parameters(), lr=training_config.learning_rate, amsgrad=True
    )

    # Epsilon Scheduler
    eps_scheduler = EpsilonScheduler(
        training_config.eps_start, training_config.eps_end, training_config.eps_decay
    )

    episode_rewards, episode_lengths = train_dqn(
        training_config=training_config,
        device=device,
        env=env,
        replay_buffer=replay_buffer,
        online_q=online_q,
        target_q=target_q,
        n_actions=n_actions,
        criterion=criterion,
        optimizer=optimizer,
        eps_scheduler=eps_scheduler,
    )
    env.close()
    print(f"Trained for {sum(episode_lengths)} environment steps")

    evaluate_policy(target_q, training_config, device)

    # The notebook's plot keeps its own name, so DQN's plot here is called dqn_script
    is_double = training_config.algorithm == "double_dqn"
    plot_name = "double_dqn" if is_double else "dqn_script"
    plot_training_statistics(
        episode_rewards=episode_rewards,
        episode_lengths=episode_lengths,
        title=f"{'Double DQN' if is_double else 'Deep Q-Learning'} Training Results",
        save_path=str(Path(__file__).with_name(f"{plot_name}_training_results.png")),
        window=25,
        show=False,
    )

    # Save Network to Disk
    # We will save target_q network as that is what we were training indirectly
    model_save_path = (
        REPOSITORY_FOLDER
        / "training_output_lunar_lander/discrete"
        / f"{'double_' if is_double else ''}deep_q_network_lunar_lander"
        / f"trained_{training_config.algorithm}"
    )
    save_model_pytorch(target_q, model_save_path)
    save_lunar_model_onnx(target_q, model_save_path)


if __name__ == "__main__":
    main()
