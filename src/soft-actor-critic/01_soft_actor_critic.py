"""Soft Actor-Critic (SAC) on Lunar Lander with continuous actions.

uv run python src/soft-actor-critic/01_soft_actor_critic.py
"""

import argparse
import copy
import math
import random
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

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


@dataclass
class Transition:
    """A single experience step in the environment."""

    state: NDArray[np.float32]
    action: NDArray[np.float32]  # as sampled, between -1 and 1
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


class SquashedGaussianActor(nn.Module):
    """
    The actor pi(a|s): an MLP that maps a state to a Gaussian for each number of the
    action. A sample from it is squashed between -1 and 1 with tanh.

    Args:
        n_observations: state dimension
        n_actions: how many numbers one action has
        hidden_sizes: tuple with hidden layer sizes
    """

    # Limits of log(sigma), as in Stable-Baselines3. They keep sigma = exp(log(sigma))
    # from becoming 0 or infinite.
    LOG_STD_MIN = -20.0
    LOG_STD_MAX = 2.0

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
        )
        self.mean_layer = nn.Linear(hidden_sizes[1], n_actions)
        # The network gives log(sigma), which may be any number. sigma must be positive.
        self.log_std_layer = nn.Linear(hidden_sizes[1], n_actions)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """The actions tanh(mu(s)) without randomness, for use after training.

        They already lie between -1 and 1. Nothing that uses them may apply tanh again.
        """
        return torch.tanh(self.mean_layer(self.net(states)))  # (..., n_actions)

    def sample(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw actions and compute their log-probabilities log pi(a|s).

        Shapes:
            states:  (..., n_observations)
            returns: actions (..., n_actions) and log-probabilities (...)
        """
        features = self.net(states)
        mean = self.mean_layer(features)
        log_std = self.log_std_layer(features).clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)

        # Reparameterization trick: the noise is drawn first, so the gradient can flow
        # through the actions into mean and log_std
        noise = torch.randn_like(mean)  # epsilon
        unsquashed_actions = mean + log_std.exp() * noise  # u
        actions = torch.tanh(unsquashed_actions)

        # log N(u; mu, sigma), where (u - mu) / sigma is the noise
        gaussian_log_probs = -0.5 * noise**2 - log_std - 0.5 * math.log(2 * math.pi)
        # log(1 - tanh(u)^2), rewritten. For large u, tanh(u) is rounded to 1, and the
        # original form would give log(0).
        tanh_corrections = 2 * (
            math.log(2)
            - unsquashed_actions
            - nn.functional.softplus(-2 * unsquashed_actions)
        )
        log_probs = (gaussian_log_probs - tanh_corrections).sum(dim=-1)
        return actions, log_probs


@torch.no_grad()
def select_action(
    actor: SquashedGaussianActor, state: NDArray[np.float32], device: torch.device
) -> NDArray[np.float32]:
    """Sample an action for one state, (n_actions,)."""
    state_t = torch.as_tensor(state, dtype=torch.float32, device=device)
    action_t, _ = actor.sample(state_t)
    return action_t.cpu().numpy()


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


def lowest_q_values(
    critics: nn.ModuleList, states: torch.Tensor, actions: torch.Tensor
) -> torch.Tensor:
    """min_i Q_i(s, a), the lower score of the two critics for every pair, (N,)."""
    q_values = torch.stack([critic(states, actions) for critic in critics])  # (2, N)
    return q_values.min(dim=0).values


@torch.no_grad()
def soft_update(target_net: nn.Module, online_net: nn.Module, tau: float) -> None:
    """target = tau * online + (1 - tau) * target, for every weight."""
    for target_weight, weight in zip(
        target_net.parameters(), online_net.parameters(), strict=True
    ):
        target_weight.lerp_(weight, tau)


# The settings of RL Baselines3 Zoo for SAC on LunarLanderContinuous-v3:
# https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/sac.yml
# What it does not list is the default of Stable-Baselines3:
# https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/sac/sac.py
# Only the seed, the logging and the number of evaluation episodes are our own.
#
# Two losses differ slightly from Stable-Baselines3, because we use the lesson's:
# it halves the critics' loss, and its temperature loss has log(alpha) in place of alpha.
@dataclass
class SACTrainingConfig:
    seed: int = 42
    total_timesteps: int = 500_000
    warmup_steps: int = 10_000  # random actions, no updates. At least batch_size.
    replay_buffer_capacity: int = 1_000_000  # more than total_timesteps: keeps all
    batch_size: int = 256  # N
    gamma: float = 0.99
    # Of the actor, the critics and the temperature. Falls linearly to 0.
    learning_rate: float = 7.3e-4
    tau: float = 0.01
    initial_alpha: float = 1.0  # the temperature before its first update
    log_interval: int = 5_000  # environment steps between two printed lines
    eval_episodes: int = 100


@torch.no_grad()
def compute_soft_td_targets(
    *,
    actor: SquashedGaussianActor,
    target_critics: nn.ModuleList,
    alpha: torch.Tensor,
    rewards: torch.Tensor,
    next_states: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Step 4: y = r + gamma * (1 - d) * (min_i Q_target_i - alpha * log pi) at (s', a').

    Shapes:
        alpha:               scalar
        rewards, terminated: (N,)
        next_states:         (N, n_observations)
        returns:             (N,), fixed numbers without a gradient
    """
    # Fresh actions from the current actor, not from the replay buffer
    next_actions, next_log_probs = actor.sample(next_states)
    next_q_values = lowest_q_values(target_critics, next_states, next_actions)
    # The entropy bonus belongs to the next state, so it is also 0 after a real ending
    soft_next_values = next_q_values - alpha * next_log_probs
    return rewards + gamma * (1.0 - terminated) * soft_next_values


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
    """Step 5: one gradient step for both critics."""
    loss = critic_loss_function(critics, states, actions, td_targets)
    # Also clears the gradients that the actor's loss has left in the critics
    critic_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    critic_optimizer.step()
    return loss.item()


def actor_loss_function(
    actor: SquashedGaussianActor,
    critics: nn.ModuleList,
    alpha: torch.Tensor,
    states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """L(phi) = mean(alpha * log pi(a|s) - min_i Q_i(s, a)), with fresh actions a.

    Shapes:
        alpha:   scalar without a gradient
        states:  (N, n_observations)
        returns: scalar loss and the log-probabilities (N,)
    """
    actions, log_probs = actor.sample(states)
    q_values = lowest_q_values(critics, states, actions)
    return (alpha * log_probs - q_values).mean(), log_probs


def update_actor(
    *,
    actor: SquashedGaussianActor,
    critics: nn.ModuleList,
    actor_optimizer: optim.Optimizer,
    alpha: torch.Tensor,
    states: torch.Tensor,
) -> tuple[float, torch.Tensor]:
    """Step 6: one gradient step for the actor. The critics do not change.

    Returns the loss and the log-probabilities (N,), which step 7 needs.
    """
    loss, log_probs = actor_loss_function(actor, critics, alpha, states)
    actor_optimizer.zero_grad(set_to_none=True)
    # The gradient flows through the critics into the actor, but this optimizer holds
    # only the actor's weights
    loss.backward()
    actor_optimizer.step()
    return loss.item(), log_probs.detach()


def temperature_loss_function(
    log_alpha: torch.Tensor, log_probs: torch.Tensor, target_entropy: float
) -> torch.Tensor:
    """L(alpha) = -alpha * mean(log pi(a|s) + target_entropy).

    Shapes:
        log_alpha: scalar
        log_probs: (N,), fixed numbers without a gradient
        returns:   scalar loss
    """
    return -log_alpha.exp() * (log_probs + target_entropy).mean()


def update_temperature(
    *,
    log_alpha: torch.Tensor,
    alpha_optimizer: optim.Optimizer,
    log_probs: torch.Tensor,
    target_entropy: float,
) -> None:
    """Step 7: raise alpha if the entropy is below its target, lower it if above."""
    loss = temperature_loss_function(log_alpha, log_probs, target_entropy)
    alpha_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    alpha_optimizer.step()


def train_sac(
    *,
    training_config: SACTrainingConfig,
    device: torch.device,
    env: gym.Env,
    replay_buffer: ReplayBuffer,
    actor: SquashedGaussianActor,
    critics: nn.ModuleList,
    target_critics: nn.ModuleList,
    log_alpha: torch.Tensor,
    target_entropy: float,
    actor_optimizer: optim.Optimizer,
    critic_optimizer: optim.Optimizer,
    alpha_optimizer: optim.Optimizer,
) -> tuple[list[float], list[int]]:
    """Train the networks and the temperature in place.

    Returns the reward and length of every episode.
    """
    episode_rewards: list[float] = []
    episode_lengths: list[int] = []
    episode_reward, episode_length = 0.0, 0
    critic_losses: list[float] = []
    q_values: list[float] = []
    entropies: list[float] = []

    # Later resets continue from this seed. The random warm-up actions need their own.
    state, _ = env.reset(seed=training_config.seed)
    env.action_space.seed(training_config.seed)

    for step in range(1, training_config.total_timesteps + 1):
        # Step 1: act. The warm-up fills the buffer with evenly spread random actions.
        # After it, the actor's own randomness explores, without any added noise.
        if step <= training_config.warmup_steps:
            action = env.action_space.sample()
        else:
            action = select_action(actor, state, device)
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

        learning_rate = training_config.learning_rate * (
            1.0 - step / training_config.total_timesteps
        )
        for optimizer in (actor_optimizer, critic_optimizer, alpha_optimizer):
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = learning_rate

        # Step 3: sample a batch
        batch = sample_batch(replay_buffer, training_config.batch_size, device)

        # Step 4: compute the soft targets. Here and in step 6, alpha is a fixed number.
        alpha = log_alpha.detach().exp()
        td_targets = compute_soft_td_targets(
            actor=actor,
            target_critics=target_critics,
            alpha=alpha,
            rewards=batch.rewards,
            next_states=batch.next_states,
            terminated=batch.terminated,
            gamma=training_config.gamma,
        )

        # Step 5: update the critics
        critic_loss = update_critics(
            critics=critics,
            critic_optimizer=critic_optimizer,
            states=batch.states,
            actions=batch.actions,
            td_targets=td_targets,
        )

        # Step 6: update the actor
        actor_loss, log_probs = update_actor(
            actor=actor,
            critics=critics,
            actor_optimizer=actor_optimizer,
            alpha=alpha,
            states=batch.states,
        )

        # Step 7: update the temperature
        update_temperature(
            log_alpha=log_alpha,
            alpha_optimizer=alpha_optimizer,
            log_probs=log_probs,
            target_entropy=target_entropy,
        )

        # Step 8: update the target critics
        soft_update(target_critics, critics, training_config.tau)

        critic_losses.append(critic_loss)
        # The actor's loss without its entropy term is minus the average lowest score
        q_values.append((alpha * log_probs).mean().item() - actor_loss)
        entropies.append(-log_probs.mean().item())
        if step % training_config.log_interval == 0 and episode_rewards:
            print(
                f"[Step {step:7d}]  "
                f"episodes={len(episode_rewards):5d}  "
                f"avg25={np.mean(episode_rewards[-25:]):8.2f}  "
                f"q_value={np.mean(q_values):8.2f}  "
                f"critic_loss={np.mean(critic_losses):9.2f}  "
                f"entropy={np.mean(entropies):6.2f}  "
                f"alpha={log_alpha.exp().item():.4f}"
            )
            critic_losses.clear()
            q_values.clear()
            entropies.clear()

    return episode_rewards, episode_lengths


@torch.no_grad()
def evaluate_policy(
    actor: SquashedGaussianActor,
    training_config: SACTrainingConfig,
    device: torch.device,
) -> float:
    """
    Run a few evaluation episodes with the actions tanh(mu(s)), without sampling.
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
    parser.add_argument("--seed", type=int, default=SACTrainingConfig.seed)
    return parser.parse_args()


def main() -> None:
    training_config = SACTrainingConfig(seed=parse_arguments().seed)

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

    actor = SquashedGaussianActor(n_observations, n_actions).to(device)
    # Two critics, each with its own random weights
    critics = nn.ModuleList(QNetwork(n_observations, n_actions) for _ in range(2))
    critics = critics.to(device)
    # The target critics start as exact copies. The actor has no target network.
    target_critics = copy.deepcopy(critics)

    # Learning log(alpha) instead of alpha keeps alpha = exp(log(alpha)) positive
    log_alpha = torch.tensor(training_config.initial_alpha, device=device).log()
    log_alpha.requires_grad_()
    target_entropy = -float(n_actions)  # minus the number of action values

    actor_optimizer = optim.Adam(actor.parameters(), lr=training_config.learning_rate)
    # One optimizer is enough for both critics. Adam scales the step of every weight on
    # its own, so the critics do not affect each other.
    critic_optimizer = optim.Adam(critics.parameters(), lr=training_config.learning_rate)
    alpha_optimizer = optim.Adam([log_alpha], lr=training_config.learning_rate)

    episode_rewards, episode_lengths = train_sac(
        training_config=training_config,
        device=device,
        env=env,
        replay_buffer=replay_buffer,
        actor=actor,
        critics=critics,
        target_critics=target_critics,
        log_alpha=log_alpha,
        target_entropy=target_entropy,
        actor_optimizer=actor_optimizer,
        critic_optimizer=critic_optimizer,
        alpha_optimizer=alpha_optimizer,
    )
    env.close()

    evaluate_policy(actor, training_config, device)

    plot_training_statistics(
        episode_rewards=episode_rewards,
        episode_lengths=episode_lengths,
        title="Soft Actor-Critic Training Results",
        save_path=str(
            Path(__file__).with_name("soft_actor_critic_training_results.png")
        ),
        window=25,
        show=False,
    )

    # Only the actor is needed to act. The critics and the temperature are training aids.
    model_save_path = (
        REPOSITORY_FOLDER
        / "training_output_lunar_lander/continuous"
        / "soft_actor_critic_lunar_lander"
        / "trained_sac"
    )
    save_model_pytorch(actor, model_save_path)
    save_lunar_model_onnx(actor, model_save_path, continuous=True)


if __name__ == "__main__":
    main()
