"""Soft Actor-Critic (SAC) on Lunar Lander with discrete actions.

uv run python src/soft-actor-critic/02_discrete_soft_actor_critic.py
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
    action: int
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
    actions: torch.Tensor  # (N,), integers
    rewards: torch.Tensor  # (N,)
    next_states: torch.Tensor  # (N, n_observations)
    terminated: torch.Tensor  # (N,), 1 where next_state is terminal, else 0


def sample_batch(
    replay_buffer: ReplayBuffer, batch_size: int, device: torch.device
) -> Batch:
    """Draw random transitions and stack them into tensors."""
    transitions = replay_buffer.sample(batch_size)

    def stack(name: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        values = np.stack([getattr(transition, name) for transition in transitions])
        return torch.as_tensor(values, dtype=dtype, device=device)

    return Batch(
        states=stack("state"),
        actions=stack("action", torch.int64),
        rewards=stack("reward"),
        next_states=stack("next_state"),
        terminated=stack("terminated"),
    )


class CategoricalActor(nn.Module):
    """
    The actor pi(a|s): an MLP that maps a state to one probability per action.

    Args:
        n_observations: state dimension
        n_actions: number of discrete actions
        hidden_sizes: tuple with hidden layer sizes
    """

    def __init__(
        self,
        n_observations: int,
        n_actions: int,
        hidden_sizes: tuple[int, int] = (512, 512),
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_observations, hidden_sizes[0]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[1], n_actions),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """The raw numbers z(s, a) before the softmax, (..., n_actions).

        The largest one belongs to the most likely action, the one to use after training.
        """
        return self.net(states)

    def action_probabilities(
        self, states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """pi(a|s) and log pi(a|s) of every action.

        Shapes:
            states:  (..., n_observations)
            returns: two tensors (..., n_actions)
        """
        # Not log(softmax(z)): a very small probability is rounded to 0, and log(0) would
        # turn the losses into NaN. log_softmax stays finite.
        log_probs = nn.functional.log_softmax(self(states), dim=-1)
        return log_probs.exp(), log_probs


@torch.no_grad()
def select_action(
    actor: CategoricalActor, state: NDArray[np.float32], device: torch.device
) -> int:
    """Sample an action for one state."""
    state_t = torch.as_tensor(state, dtype=torch.float32, device=device)
    probs, _ = actor.action_probabilities(state_t)
    return int(torch.multinomial(probs, num_samples=1).item())


class QNetwork(nn.Module):
    """
    A critic Q(s, a): an MLP that maps a state to one score per action.

    Args:
        n_observations: state dimension
        n_actions: number of discrete actions
        hidden_sizes: tuple with hidden layer sizes
    """

    def __init__(
        self,
        n_observations: int,
        n_actions: int,
        hidden_sizes: tuple[int, int] = (512, 512),
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_observations, hidden_sizes[0]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[1], n_actions),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """Q(s, a) of every action, (N, n_observations) -> (N, n_actions)."""
        return self.net(states)


def lowest_q_values(critics: nn.ModuleList, states: torch.Tensor) -> torch.Tensor:
    """min_i Q_i(s, a), the lower score of the two critics per action, (N, n_actions)."""
    q_values = torch.stack([critic(states) for critic in critics])  # (2, N, n_actions)
    return q_values.min(dim=0).values


@torch.no_grad()
def soft_update(target_net: nn.Module, online_net: nn.Module, tau: float) -> None:
    """target = tau * online + (1 - tau) * target, for every weight."""
    for target_weight, weight in zip(
        target_net.parameters(), online_net.parameters(), strict=True
    ):
        target_weight.lerp_(weight, tau)


# The settings that Xu et al. (2021) list for discrete SAC with a target entropy that is
# lowered during training. They tested it, and fixed targets like ours, on Lunar Lander
# for 1 million steps, among other tasks (Tables 1 and 2):
# https://arxiv.org/abs/2112.02852
# The paper does not list these two:
# - warmup_steps is our own choice, the same as in 01_soft_actor_critic.py.
# - initial_alpha is the value of CleanRL's discrete SAC, which is written for Atari:
#   https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/sac_atari.py
# The seed, the logging and the number of evaluation episodes are our own as well.
#
# The paper halves the critics' loss. We use the lesson's, without the half.
@dataclass
class SACTrainingConfig:
    seed: int = 42
    total_timesteps: int = 1_000_000
    warmup_steps: int = 10_000  # random actions, no updates. At least batch_size.
    replay_buffer_capacity: int = 100_000
    batch_size: int = 256  # N
    gamma: float = 0.99
    learning_rate: float = 3e-4  # of the actor, the critics and the temperature
    tau: float = 0.005
    initial_alpha: float = 1.0  # the temperature before its first update
    # The target entropy as a share of log(n_actions), the entropy of a policy that
    # chooses evenly. A share close to 1 keeps the policy almost random. Of the fixed
    # shares 0.98, 0.5 and 0.01, the paper got its best Lunar Lander result with 0.5.
    target_entropy_ratio: float = 0.5
    log_interval: int = 5_000  # environment steps between two printed lines
    eval_episodes: int = 100


@torch.no_grad()
def compute_soft_td_targets(
    *,
    actor: CategoricalActor,
    target_critics: nn.ModuleList,
    alpha: torch.Tensor,
    rewards: torch.Tensor,
    next_states: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Step 4: y = r + gamma * (1 - d) * V(s'), with the soft value
    V(s') = sum_a pi(a|s') * (min_i Q_target_i(s', a) - alpha * log pi(a|s')).

    Shapes:
        alpha:               scalar
        rewards, terminated: (N,)
        next_states:         (N, n_observations)
        returns:             (N,), fixed numbers without a gradient
    """
    # The probabilities of the current actor. No next action is drawn.
    next_probs, next_log_probs = actor.action_probabilities(next_states)
    next_q_values = lowest_q_values(target_critics, next_states)  # (N, n_actions)
    # The entropy bonus belongs to the next state, so it is also 0 after a real ending
    soft_next_q_values = next_q_values - alpha * next_log_probs
    soft_next_values = (next_probs * soft_next_q_values).sum(dim=-1)  # V(s'), (N,)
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
        actions:    (N,), the stored actions
        td_targets: (N,), fixed numbers without a gradient
        returns:    scalar loss
    """
    losses = []
    for critic in critics:
        # Of the Q-values in each row, only the one of the stored action
        q_values = critic(states).gather(dim=1, index=actions.unsqueeze(1)).squeeze(1)
        losses.append(nn.functional.mse_loss(q_values, td_targets))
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
    critic_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    critic_optimizer.step()
    return loss.item()


def actor_loss_function(
    actor: CategoricalActor,
    critics: nn.ModuleList,
    alpha: torch.Tensor,
    states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """L(phi) = mean over s of sum_a pi(a|s) * (alpha * log pi(a|s) - min_i Q_i(s, a)).

    Shapes:
        alpha:   scalar without a gradient
        states:  (N, n_observations)
        returns: scalar loss and the entropy of the policy in every state (N,)
    """
    probs, log_probs = actor.action_probabilities(states)  # (N, n_actions)
    # The gradient flows through the probabilities. The scores are fixed numbers.
    with torch.no_grad():
        q_values = lowest_q_values(critics, states)  # (N, n_actions)
    loss = (probs * (alpha * log_probs - q_values)).sum(dim=-1).mean()
    entropies = -(probs * log_probs).sum(dim=-1)
    return loss, entropies


def update_actor(
    *,
    actor: CategoricalActor,
    critics: nn.ModuleList,
    actor_optimizer: optim.Optimizer,
    alpha: torch.Tensor,
    states: torch.Tensor,
) -> tuple[float, torch.Tensor]:
    """Step 6: one gradient step for the actor. The critics do not change.

    Returns the loss and the entropies (N,), which step 7 needs.
    """
    loss, entropies = actor_loss_function(actor, critics, alpha, states)
    actor_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    actor_optimizer.step()
    return loss.item(), entropies.detach()


def temperature_loss_function(
    log_alpha: torch.Tensor, entropies: torch.Tensor, target_entropy: float
) -> torch.Tensor:
    """L(alpha) = alpha * mean(entropy of pi(.|s) - target_entropy).

    Shapes:
        log_alpha: scalar
        entropies: (N,), fixed numbers without a gradient
        returns:   scalar loss
    """
    return log_alpha.exp() * (entropies - target_entropy).mean()


def update_temperature(
    *,
    log_alpha: torch.Tensor,
    alpha_optimizer: optim.Optimizer,
    entropies: torch.Tensor,
    target_entropy: float,
) -> None:
    """Step 7: raise alpha if the entropy is below its target, lower it if above."""
    loss = temperature_loss_function(log_alpha, entropies, target_entropy)
    alpha_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    alpha_optimizer.step()


def train_sac(
    *,
    training_config: SACTrainingConfig,
    device: torch.device,
    env: gym.Env,
    replay_buffer: ReplayBuffer,
    actor: CategoricalActor,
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
            action = int(env.action_space.sample())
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
        actor_loss, policy_entropies = update_actor(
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
            entropies=policy_entropies,
            target_entropy=target_entropy,
        )

        # Step 8: update the target critics
        soft_update(target_critics, critics, training_config.tau)

        critic_losses.append(critic_loss)
        # The actor's loss without its entropy term is minus the average lowest score
        q_values.append(-(alpha * policy_entropies).mean().item() - actor_loss)
        entropies.append(policy_entropies.mean().item())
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
    actor: CategoricalActor,
    training_config: SACTrainingConfig,
    device: torch.device,
) -> float:
    """
    Run a few evaluation episodes with the most likely action, without sampling.
    Returns the mean reward per episode.
    """
    # A separate environment, with seeds that training did not use
    eval_env = gym.make("LunarLander-v3", continuous=False)
    total_reward = 0.0

    for episode in range(training_config.eval_episodes):
        state, _ = eval_env.reset(seed=training_config.seed + 10_000 + episode)
        terminated = truncated = False
        while not (terminated or truncated):
            state_t = torch.as_tensor(state, dtype=torch.float32, device=device)
            action = int(actor(state_t).argmax().item())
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

    # Initialize environment (discrete actions)
    env = gym.make("LunarLander-v3", continuous=False)
    n_actions = env.action_space.n
    n_observations = env.observation_space.shape[0]
    print(f"Number of actions: {n_actions}")
    print(f"Number of state observations: {n_observations}")

    replay_buffer = ReplayBuffer(training_config.replay_buffer_capacity)

    actor = CategoricalActor(n_observations, n_actions).to(device)
    # Two critics, each with its own random weights
    critics = nn.ModuleList(QNetwork(n_observations, n_actions) for _ in range(2))
    critics = critics.to(device)
    # The target critics start as exact copies. The actor has no target network.
    target_critics = copy.deepcopy(critics)

    # Learning log(alpha) instead of alpha keeps alpha = exp(log(alpha)) positive
    log_alpha = torch.tensor(training_config.initial_alpha, device=device).log()
    log_alpha.requires_grad_()
    target_entropy = training_config.target_entropy_ratio * math.log(n_actions)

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
        title="Discrete Soft Actor-Critic Training Results",
        save_path=str(
            Path(__file__).with_name("discrete_soft_actor_critic_training_results.png")
        ),
        window=25,
        show=False,
    )

    # Only the actor is needed to act. The critics and the temperature are training aids.
    model_save_path = (
        REPOSITORY_FOLDER
        / "training_output_lunar_lander/discrete"
        / "discrete_soft_actor_critic_lunar_lander"
        / "trained_discrete_sac"
    )
    save_model_pytorch(actor, model_save_path)
    save_lunar_model_onnx(actor, model_save_path)


if __name__ == "__main__":
    main()
