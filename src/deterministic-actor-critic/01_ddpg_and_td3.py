"""Deep Deterministic Policy Gradient (DDPG) and Twin Delayed DDPG (TD3) on Lunar Lander.

Both choose continuous actions. One setting switches between the algorithms:
    td3   with TD3's three changes: two critics, delayed updates, smoothing (default)
    ddpg  without them

uv run python src/deterministic-actor-critic/01_ddpg_and_td3.py
"""

import argparse
import copy
import random
import sys
from collections import deque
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

Algorithm = Literal["td3", "ddpg"]


@dataclass
class Transition:
    """A single experience step in the environment."""

    state: NDArray[np.float32]
    action: NDArray[np.float32]  # as taken, with the exploration noise
    reward: float
    next_state: NDArray[np.float32]
    # The done flag d of the lesson. False when only the time limit ended the episode,
    # because the next state then still has a value.
    terminated: bool


class ReplayBuffer:
    """Fixed-size buffer to store and sample transitions for experience replay."""

    def __init__(self, capacity: int) -> None:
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


@dataclass
class Batch:
    """N transitions from the replay buffer, as tensors."""

    states: torch.Tensor  # (N, n_observations)
    actions: torch.Tensor  # (N, n_actions)
    rewards: torch.Tensor  # (N,)
    next_states: torch.Tensor  # (N, n_observations)
    terminated: torch.Tensor  # (N,), 1 where next_state is terminal, else 0


def sample_batch(
    replay_buffer: ReplayBuffer, batch_size: int, device: torch.device
) -> Batch:
    """Draw random transitions and stack them into tensors."""
    transitions = replay_buffer.sample(batch_size)

    def stack(name: str) -> torch.Tensor:
        values = np.stack([getattr(transition, name) for transition in transitions])
        return torch.as_tensor(values, dtype=torch.float32, device=device)

    return Batch(
        states=stack("state"),
        actions=stack("action"),
        rewards=stack("reward"),
        next_states=stack("next_state"),
        terminated=stack("terminated"),
    )


class DeterministicActor(nn.Module):
    """
    The actor mu(s): an MLP that maps a state to one exact action.

    Args:
        n_observations: state dimension
        n_actions: how many numbers one action has
        hidden_sizes: tuple with hidden layer sizes
    """

    def __init__(
        self,
        n_observations: int,
        n_actions: int,
        hidden_sizes: tuple[int, int] = (400, 300),
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_observations, hidden_sizes[0]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[1], n_actions),
            # Part of the network, so its output is already a valid action. Nothing that
            # uses the actor may apply tanh again.
            nn.Tanh(),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """The actions mu(s), each number between -1 and 1, (..., n_actions)."""
        return self.net(states)


class QNetwork(nn.Module):
    """
    A critic Q(s, a): an MLP that maps a state and an action to one score.

    Args:
        n_observations: state dimension
        n_actions: how many numbers one action has
        hidden_sizes: tuple with hidden layer sizes
    """

    def __init__(
        self,
        n_observations: int,
        n_actions: int,
        hidden_sizes: tuple[int, int] = (400, 300),
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_observations + n_actions, hidden_sizes[0]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[1], 1),
        )

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Q(s, a), (N, n_observations) and (N, n_actions) -> (N,)."""
        return self.net(torch.cat([states, actions], dim=-1)).squeeze(-1)


@torch.no_grad()
def select_action_with_noise(
    actor: DeterministicActor,
    state: NDArray[np.float32],
    exploration_noise_std: float,
    device: torch.device,
) -> NDArray[np.float32]:
    """a = clip(mu(s) + sigma * epsilon, -1, 1) for one state, (n_actions,)."""
    state_t = torch.as_tensor(state, dtype=torch.float32, device=device)
    action_t = actor(state_t)
    noise = exploration_noise_std * torch.randn_like(action_t)
    return (action_t + noise).clamp(-1.0, 1.0).cpu().numpy()


@torch.no_grad()
def soft_update(target_net: nn.Module, online_net: nn.Module, tau: float) -> None:
    """target = tau * online + (1 - tau) * target, for every weight."""
    for target_weight, weight in zip(
        target_net.parameters(), online_net.parameters(), strict=True
    ):
        target_weight.lerp_(weight, tau)


# The settings of RL Baselines3 Zoo for LunarLanderContinuous-v3, the same for both:
# https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/td3.yml
# https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ddpg.yml
# What they do not list is the default of Stable-Baselines3:
# https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/td3/td3.py
# https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/ddpg/ddpg.py
# `gamma` and `total_timesteps` are tuned here: the Zoo's values leave TD3 below 200.
# DDPG needs other values, see DDPG_SETTINGS.
# The seed, the logging and the number of evaluation episodes are our own, too.
# Stable-Baselines3 also adds the exploration noise to the random warm-up actions.
@dataclass
class TD3TrainingConfig:
    seed: int = 42
    algorithm: Algorithm = "td3"

    # The three changes of TD3. "ddpg" replaces these values, see __post_init__.
    n_critics: int = 2  # 1 turns off the minimum of two critics
    actor_delay: int = 2  # K, 1 updates the actor at every step
    target_noise_std: float = 0.2  # sigma_target, 0 turns off the smoothing
    target_noise_clip: float = 0.5  # c

    total_timesteps: int = 500_000  # the Zoo uses 300,000
    warmup_steps: int = 10_000  # random actions, no updates. At least batch_size.
    replay_buffer_capacity: int = 200_000
    batch_size: int = 256  # N
    # The Zoo uses 0.98. With 0.99, rewards far in the future count more: one that comes
    # 100 steps later, such as the landing, has a weight of 0.37 instead of 0.13.
    gamma: float = 0.99
    learning_rate: float = 1e-3  # of the actor and the critics
    tau: float = 0.005
    exploration_noise_std: float = 0.1  # sigma
    log_interval: int = 5_000  # environment steps between two printed lines
    eval_episodes: int = 100

    def __post_init__(self) -> None:
        if self.algorithm == "ddpg":
            self.n_critics = 1
            self.actor_delay = 1
            self.target_noise_std = 0.0


# Tuned here for DDPG, which stays below 200 with the Zoo's values as well. Even with
# these, it does not pass on every seed: its scores swing by 100 points and more during
# training.
DDPG_SETTINGS = {
    "total_timesteps": 600_000,
    "gamma": 0.98,  # the Zoo's value. TD3's 0.99 gave lower scores here.
    "learning_rate": 3e-4,  # the Zoo uses 1e-3
    "exploration_noise_std": 0.2,  # the Zoo uses 0.1
}


@torch.no_grad()
def choose_next_actions(
    target_actor: DeterministicActor,
    next_states: torch.Tensor,
    target_noise_std: float,
    target_noise_clip: float,
) -> torch.Tensor:
    """Step 4: the target actor's actions plus clipped noise, (N, n_actions).

    With `target_noise_std` = 0, as in DDPG, they are the target actor's own actions.
    """
    next_actions = target_actor(next_states)
    noise = target_noise_std * torch.randn_like(next_actions)
    noise = noise.clamp(-target_noise_clip, target_noise_clip)
    return (next_actions + noise).clamp(-1.0, 1.0)


@torch.no_grad()
def compute_td_targets(
    *,
    target_critics: nn.ModuleList,
    rewards: torch.Tensor,
    next_states: torch.Tensor,
    next_actions: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Step 5: y = r + gamma * (1 - d) * min_i Q_target_i(s', a').

    Shapes:
        rewards, terminated: (N,)
        next_states:         (N, n_observations)
        next_actions:        (N, n_actions)
        returns:             (N,), fixed numbers without a gradient
    """
    next_q_values = torch.stack(
        [target_critic(next_states, next_actions) for target_critic in target_critics]
    )  # (n_critics, N)
    # With a single critic, as in DDPG, the minimum is that critic's own score
    lowest_next_q_values = next_q_values.min(dim=0).values  # (N,)
    return rewards + gamma * (1.0 - terminated) * lowest_next_q_values


def critic_loss_function(
    critics: nn.ModuleList,
    states: torch.Tensor,
    actions: torch.Tensor,
    td_targets: torch.Tensor,
) -> torch.Tensor:
    """L(theta_1) + L(theta_2), each the mean of (Q(s, a) - y)^2 with the same targets.

    No weight belongs to both critics, so the gradient of the sum gives each critic the
    gradient of its own loss.

    Shapes:
        states:     (N, n_observations)
        actions:    (N, n_actions), the stored actions
        td_targets: (N,), fixed numbers without a gradient
        returns:    scalar loss
    """
    losses = [
        nn.functional.mse_loss(critic(states, actions), td_targets) for critic in critics
    ]
    return torch.stack(losses).sum()


def update_critics(
    *,
    critics: nn.ModuleList,
    critic_optimizer: optim.Optimizer,
    states: torch.Tensor,
    actions: torch.Tensor,
    td_targets: torch.Tensor,
) -> float:
    """Step 6: one gradient step for every critic."""
    loss = critic_loss_function(critics, states, actions, td_targets)
    # Also clears the gradients that the actor's loss has left in the first critic
    critic_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    critic_optimizer.step()
    return loss.item()


def actor_loss_function(
    actor: DeterministicActor, critic: QNetwork, states: torch.Tensor
) -> torch.Tensor:
    """L(phi) = -mean(Q(s, mu(s))), with the actor's own actions, not the stored ones.

    Shapes:
        states:  (N, n_observations)
        returns: scalar loss
    """
    return -critic(states, actor(states)).mean()


def update_actor(
    *,
    actor: DeterministicActor,
    critic: QNetwork,
    actor_optimizer: optim.Optimizer,
    states: torch.Tensor,
) -> float:
    """Step 7: one gradient step for the actor. The critic does not change."""
    loss = actor_loss_function(actor, critic, states)
    actor_optimizer.zero_grad(set_to_none=True)
    # The gradient flows through the critic into the actor, but this optimizer holds
    # only the actor's weights
    loss.backward()
    actor_optimizer.step()
    return loss.item()


def train_td3(
    *,
    training_config: TD3TrainingConfig,
    device: torch.device,
    env: gym.Env,
    replay_buffer: ReplayBuffer,
    actor: DeterministicActor,
    target_actor: DeterministicActor,
    critics: nn.ModuleList,
    target_critics: nn.ModuleList,
    actor_optimizer: optim.Optimizer,
    critic_optimizer: optim.Optimizer,
) -> tuple[list[float], list[int]]:
    """Train the networks in place. Returns the reward and length of every episode."""
    # `algorithm` turns off TD3's changes only while the config is being created
    if training_config.algorithm == "ddpg" and training_config.n_critics != 1:
        raise ValueError('For DDPG, create TD3TrainingConfig(algorithm="ddpg")')

    episode_rewards: list[float] = []
    episode_lengths: list[int] = []
    episode_reward, episode_length = 0.0, 0
    critic_losses: list[float] = []
    q_values: list[float] = []

    # Later resets continue from this seed. The random warm-up actions need their own.
    state, _ = env.reset(seed=training_config.seed)
    env.action_space.seed(training_config.seed)

    for step in range(1, training_config.total_timesteps + 1):
        # Step 1: act. A new actor gives similar actions everywhere, so the warm-up
        # fills the buffer with random actions instead.
        if step <= training_config.warmup_steps:
            action = env.action_space.sample()
        else:
            action = select_action_with_noise(
                actor, state, training_config.exploration_noise_std, device
            )
        next_state, reward, terminated, truncated, _ = env.step(action)

        # Step 2: store the transition
        replay_buffer.push(
            Transition(
                state=state,
                action=action,
                reward=float(reward),
                next_state=next_state,
                terminated=terminated,
            )
        )

        episode_reward += float(reward)
        episode_length += 1
        state = next_state
        if terminated or truncated:
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            episode_reward, episode_length = 0.0, 0
            state, _ = env.reset()

        if step <= training_config.warmup_steps:
            continue

        # Step 3: sample a batch
        batch = sample_batch(replay_buffer, training_config.batch_size, device)

        # Step 4: choose the next actions
        next_actions = choose_next_actions(
            target_actor,
            batch.next_states,
            training_config.target_noise_std,
            training_config.target_noise_clip,
        )

        # Step 5: compute the targets
        td_targets = compute_td_targets(
            target_critics=target_critics,
            rewards=batch.rewards,
            next_states=batch.next_states,
            next_actions=next_actions,
            terminated=batch.terminated,
            gamma=training_config.gamma,
        )

        # Step 6: update the critics
        critic_loss = update_critics(
            critics=critics,
            critic_optimizer=critic_optimizer,
            states=batch.states,
            actions=batch.actions,
            td_targets=td_targets,
        )
        critic_losses.append(critic_loss)

        # Steps 7 and 8 follow only at every K-th update of the critics
        update_number = step - training_config.warmup_steps
        if update_number % training_config.actor_delay == 0:
            # Step 7: update the actor, always with the first critic
            actor_loss = update_actor(
                actor=actor,
                critic=critics[0],
                actor_optimizer=actor_optimizer,
                states=batch.states,
            )
            q_values.append(-actor_loss)

            # Step 8: update the target networks
            soft_update(target_actor, actor, training_config.tau)
            soft_update(target_critics, critics, training_config.tau)

        if step % training_config.log_interval == 0 and episode_rewards and q_values:
            # q_value is the first critic's average score for the actor's own actions
            print(
                f"[Step {step:7d}]  "
                f"episodes={len(episode_rewards):5d}  "
                f"avg25={np.mean(episode_rewards[-25:]):8.2f}  "
                f"q_value={np.mean(q_values):8.2f}  "
                f"critic_loss={np.mean(critic_losses):9.2f}"
            )
            critic_losses.clear()
            q_values.clear()

    return episode_rewards, episode_lengths


@torch.no_grad()
def evaluate_policy(
    actor: DeterministicActor, training_config: TD3TrainingConfig, device: torch.device
) -> float:
    """
    Run the evaluation episodes with the actor's own actions, without noise.
    Returns the mean reward per episode.
    """
    # A separate environment, with seeds that training did not use
    eval_env = gym.make("LunarLander-v3", continuous=True)
    total_reward = 0.0

    for episode in range(training_config.eval_episodes):
        state, _ = eval_env.reset(seed=training_config.seed + 10_000 + episode)
        terminated = truncated = False
        while not (terminated or truncated):
            state_t = torch.as_tensor(state, dtype=torch.float32, device=device)
            action = actor(state_t).cpu().numpy()  # (n_actions,)
            state, reward, terminated, truncated, _ = eval_env.step(action)
            total_reward += float(reward)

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
    parser.add_argument("--seed", type=int, default=TD3TrainingConfig.seed)
    parser.add_argument(
        "--algorithm", choices=get_args(Algorithm), default=TD3TrainingConfig.algorithm
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    tuned_settings = DDPG_SETTINGS if arguments.algorithm == "ddpg" else {}
    training_config = TD3TrainingConfig(
        seed=arguments.seed, algorithm=arguments.algorithm, **tuned_settings
    )

    # PyTorch draws the initial weights and all noise, and `random` draws the batches.
    # The environment gets its seed at its first reset, in the training function.
    torch.manual_seed(training_config.seed)
    random.seed(training_config.seed)

    # With networks this small, moving data to a Mac's GPU (MPS) costs more time than the
    # GPU saves, so a Mac trains on its CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device: ", device)

    # Initialize environment (continuous actions)
    env = gym.make("LunarLander-v3", continuous=True)
    n_actions = env.action_space.shape[0]
    n_observations = env.observation_space.shape[0]
    print(f"Numbers in one action: {n_actions}")
    print(f"Number of state observations: {n_observations}")

    replay_buffer = ReplayBuffer(training_config.replay_buffer_capacity)

    actor = DeterministicActor(n_observations, n_actions).to(device)
    # Every critic starts from its own random weights
    critics = nn.ModuleList(
        QNetwork(n_observations, n_actions) for _ in range(training_config.n_critics)
    ).to(device)

    # The target networks start as exact copies
    target_actor = copy.deepcopy(actor)
    target_critics = copy.deepcopy(critics)

    actor_optimizer = optim.Adam(actor.parameters(), lr=training_config.learning_rate)
    # One optimizer is enough for both critics. Adam scales the step of every weight on
    # its own, so the critics do not affect each other.
    critic_optimizer = optim.Adam(critics.parameters(), lr=training_config.learning_rate)

    episode_rewards, episode_lengths = train_td3(
        training_config=training_config,
        device=device,
        env=env,
        replay_buffer=replay_buffer,
        actor=actor,
        target_actor=target_actor,
        critics=critics,
        target_critics=target_critics,
        actor_optimizer=actor_optimizer,
        critic_optimizer=critic_optimizer,
    )
    env.close()

    evaluate_policy(actor, training_config, device)

    output_name = training_config.algorithm
    plot_training_statistics(
        episode_rewards=episode_rewards,
        episode_lengths=episode_lengths,
        title=f"{output_name.upper()} Training Results",
        save_path=str(Path(__file__).with_name(f"{output_name}_training_results.png")),
        window=25,
        show=False,
    )

    # Only the actor is needed to act. The critics and the target networks are training
    # aids.
    model_save_path = (
        REPOSITORY_FOLDER
        / "training_output_lunar_lander/continuous"
        / f"{output_name}_lunar_lander"
        / f"trained_{output_name}"
    )
    save_model_pytorch(actor, model_save_path)
    save_lunar_model_onnx(actor, model_save_path, continuous=True)


if __name__ == "__main__":
    main()
