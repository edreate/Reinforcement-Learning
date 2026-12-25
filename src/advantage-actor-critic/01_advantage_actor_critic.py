"""Advantage Actor-Critic (A2C) with Generalized Advantage Estimation on LunarLander-v3.

uv run python src/advantage-actor-critic/01_advantage_actor_critic.py
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from gymnasium.vector import AutoresetMode
from numpy.typing import NDArray
from torch.distributions import Categorical

sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils.model_saver import save_lunar_model_onnx, save_model_pytorch
from utils.plot_rl_results import plot_training_statistics

REPOSITORY_FOLDER = Path(__file__).resolve().parents[2]


class PolicyNetwork(nn.Module):
    """
    The actor: an MLP that maps a state to one output per discrete action.

    Args:
        n_observations: state dimension
        n_actions: number of discrete actions
        hidden_sizes: tuple with hidden layer sizes
    """

    def __init__(
        self,
        n_observations: int,
        n_actions: int,
        hidden_sizes: tuple[int, int] = (64, 64),
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_observations, hidden_sizes[0]),
            nn.Tanh(),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.Tanh(),
            nn.Linear(hidden_sizes[1], n_actions),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """The outputs z(s, a) before the softmax, (B, n_actions)."""
        return self.net(states)

    def distribution(self, states: torch.Tensor) -> Categorical:
        """The policy pi(a | s). `Categorical` applies the softmax to the outputs."""
        return Categorical(logits=self(states))


class ValueNetwork(nn.Module):
    """
    The critic: an MLP that predicts V(s), the average return that follows a state.

    Args:
        n_observations: state dimension
        hidden_sizes: tuple with hidden layer sizes
    """

    def __init__(
        self, n_observations: int, hidden_sizes: tuple[int, int] = (64, 64)
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_observations, hidden_sizes[0]),
            nn.Tanh(),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.Tanh(),
            nn.Linear(hidden_sizes[1], 1),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """V(s) for every state, (..., n_observations) -> (...)."""
        return self.net(states).squeeze(-1)


@dataclass
class Batch:
    """T steps from each of K environments. Column k belongs to environment k."""

    states: torch.Tensor  # (T, K, n_observations)
    actions: torch.Tensor  # (T, K) int64
    rewards: torch.Tensor  # (T, K)
    next_states: torch.Tensor  # (T, K, n_observations), reached by the actions
    terminated: torch.Tensor  # (T, K), 1 where next_state is terminal, else 0
    truncated: torch.Tensor  # (T, K), 1 where the time limit was reached, else 0


def reached_states(
    next_states: NDArray[np.float32], done: NDArray[np.bool_], infos: dict
) -> NDArray[np.float32]:
    """The states that the actions led to, (K, n_observations).

    Where an episode is over, `next_states` already holds the first state of the next
    episode. The last state of the finished one is in `infos["final_obs"]`.
    """
    reached = next_states.copy()
    if done.any():
        reached[done] = np.stack(infos["final_obs"][done])
    return reached


@torch.no_grad()
def collect_batch(
    *,
    envs: gym.vector.VectorEnv,
    policy: PolicyNetwork,
    states: NDArray[np.float32],
    num_steps: int,
    device: torch.device,
) -> tuple[Batch, NDArray[np.float32]]:
    """Run the policy for `num_steps` steps in every environment.

    `states` are the current states of the environments, (K, n_observations). Returns
    the batch and the states from which the next batch continues.
    """
    steps = []
    for _ in range(num_steps):
        states_t = torch.as_tensor(states, dtype=torch.float32, device=device)
        actions = policy.distribution(states_t).sample().cpu().numpy()  # (K,)
        next_states, rewards, terminated, truncated, infos = envs.step(actions)
        reached = reached_states(next_states, terminated | truncated, infos)

        steps.append((states, actions, rewards, reached, terminated, truncated))
        states = next_states

    def stack(arrays: tuple[NDArray, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.as_tensor(np.stack(arrays), dtype=dtype, device=device)

    columns = list(zip(*steps, strict=True))
    batch = Batch(
        states=stack(columns[0], torch.float32),
        actions=stack(columns[1], torch.long),
        rewards=stack(columns[2], torch.float32),
        next_states=stack(columns[3], torch.float32),
        terminated=stack(columns[4], torch.float32),
        truncated=stack(columns[5], torch.float32),
    )
    return batch, states


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> torch.Tensor:
    """A_t = delta_t + gamma * lambda * A_{t+1}, backwards through the batch.

    Shapes:
        all inputs: (T, K), `next_values` are V of the states that the actions led to
        returns:    (T, K)
    """
    # Only a terminal state has no future. After a time limit or the end of the batch,
    # the episode could have gone on, so V(s_{t+1}) counts.
    td_errors = rewards + gamma * (1.0 - terminated) * next_values - values
    # Both ways to end an episode stop the sum, because the next row belongs to a new one
    episode_continues = (1.0 - terminated) * (1.0 - truncated)

    advantages = torch.zeros_like(rewards)
    # Nothing was collected after the batch, so every sum starts at 0
    next_advantage = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        next_advantage = (
            td_errors[t] + gamma * gae_lambda * episode_continues[t] * next_advantage
        )
        advantages[t] = next_advantage
    return advantages


class EpisodeTracker:
    """Adds up the reward and length of every episode while the batches come in."""

    def __init__(self, num_envs: int) -> None:
        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int] = []
        self.running_rewards = np.zeros(num_envs)
        self.running_lengths = np.zeros(num_envs, dtype=np.int64)

    def add(self, batch: Batch) -> None:
        """Add a batch and store the episodes that ended in it."""
        batch_rewards = batch.rewards.cpu().numpy()
        batch_done = (batch.terminated + batch.truncated).cpu().numpy() > 0
        for rewards, done in zip(batch_rewards, batch_done, strict=True):
            self.running_rewards += rewards
            self.running_lengths += 1
            self.episode_rewards.extend(self.running_rewards[done].tolist())
            self.episode_lengths.extend(self.running_lengths[done].tolist())
            self.running_rewards[done] = 0.0
            self.running_lengths[done] = 0


# The starting point was RL Baselines3 Zoo's setting for A2C on LunarLander-v3:
# https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/a2c.yml
# What it does not list is the default of Stable-Baselines3:
# https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/a2c/a2c.py
# Tuned here, with the Zoo's or Stable-Baselines3's value in brackets: total_timesteps
# (200,000), num_steps (5), gae_lambda (1.0) and both learning rates (8.3e-4). The seed,
# the logging and the number of evaluation episodes are our own.
#
# Stable-Baselines3 minimizes the sum of both losses with one optimizer, and so needs a
# weight for the critic's loss and clips both gradients together. Our networks have an
# optimizer each, so there is no weight, and each gradient is clipped on its own. We
# also keep PyTorch's initial weights instead of orthogonal ones.
@dataclass
class A2CTrainingConfig:
    seed: int = 42
    total_timesteps: int = 10_000_000  # all environments together
    num_envs: int = 8  # K
    num_steps: int = 32  # t_max, so a batch has 8 * 32 = 256 steps
    # The lesson's example uses 0.99. With 0.995, rewards far in the future count more:
    # one that comes 200 steps later has a weight of 0.37 instead of 0.13.
    gamma: float = 0.995
    # As in the lesson's example. The 32nd TD error of a batch has a weight of 0.17.
    gae_lambda: float = 0.95
    # beta. So small that the bonus has almost no effect at the size of Lunar Lander's
    # rewards. The A3C paper used 0.01 for Atari games.
    entropy_coef: float = 1e-5
    # The critic learns 25 times faster than the actor, because every advantage depends
    # on its predictions. Both rates fall linearly to 0.
    policy_learning_rate: float = 2e-4
    value_learning_rate: float = 5e-3
    rmsprop_alpha: float = 0.99
    rmsprop_eps: float = 1e-5
    grad_clip_norm: float = 0.5
    log_interval: int = 100  # updates between two printed lines
    eval_episodes: int = 100


def policy_loss_function(
    policy: PolicyNetwork,
    states: torch.Tensor,
    actions: torch.Tensor,
    advantages: torch.Tensor,
    entropy_coef: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """L(theta) = -mean(log pi(a_t | s_t) * A_t + beta * H(pi(. | s_t))).

    Shapes:
        states:     (T, K, n_observations)
        actions:    (T, K) int64
        advantages: (T, K), fixed numbers without a gradient
        returns:    scalar loss, scalar mean entropy
    """
    distribution = policy.distribution(states)
    log_probs = distribution.log_prob(actions)  # (T, K)
    entropy = distribution.entropy()  # (T, K)
    # Optimizers minimize, so the minus sign turns their descent into ascent
    loss = -(log_probs * advantages + entropy_coef * entropy).mean()
    return loss, entropy.mean()


def update_policy(
    *,
    policy: PolicyNetwork,
    policy_optimizer: optim.Optimizer,
    states: torch.Tensor,
    actions: torch.Tensor,
    advantages: torch.Tensor,
    entropy_coef: float,
    grad_clip_norm: float,
) -> tuple[float, float]:
    """One gradient step for the actor. Returns the loss and the mean entropy."""
    loss, entropy = policy_loss_function(
        policy, states, actions, advantages, entropy_coef
    )
    policy_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), grad_clip_norm)
    policy_optimizer.step()
    return loss.item(), entropy.item()


def value_loss_function(
    value_net: ValueNetwork, states: torch.Tensor, value_targets: torch.Tensor
) -> torch.Tensor:
    """L(phi) = mean((V(s_t) - y_t)^2).

    Shapes:
        states:        (T, K, n_observations)
        value_targets: (T, K), the targets y_t, fixed numbers without a gradient
        returns:       scalar loss
    """
    return nn.functional.mse_loss(value_net(states), value_targets)


def update_value_net(
    *,
    value_net: ValueNetwork,
    value_optimizer: optim.Optimizer,
    states: torch.Tensor,
    value_targets: torch.Tensor,
    grad_clip_norm: float,
) -> float:
    """One gradient step for the critic."""
    loss = value_loss_function(value_net, states, value_targets)
    value_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(value_net.parameters(), grad_clip_norm)
    value_optimizer.step()
    return loss.item()


def train_a2c(
    *,
    training_config: A2CTrainingConfig,
    device: torch.device,
    envs: gym.vector.VectorEnv,
    policy: PolicyNetwork,
    value_net: ValueNetwork,
    policy_optimizer: optim.Optimizer,
    value_optimizer: optim.Optimizer,
) -> tuple[list[float], list[int]]:
    """Train both networks in place. Returns the reward and length of every episode."""
    tracker = EpisodeTracker(envs.num_envs)
    steps_per_batch = envs.num_envs * training_config.num_steps  # N = K * t_max
    n_updates = training_config.total_timesteps // steps_per_batch

    # Every environment gets its own seed here. Later resets continue from it.
    states, _ = envs.reset(seed=training_config.seed)

    for update in range(n_updates):
        remaining = 1.0 - update / n_updates
        for optimizer, learning_rate in (
            (policy_optimizer, training_config.policy_learning_rate),
            (value_optimizer, training_config.value_learning_rate),
        ):
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = learning_rate * remaining

        # Steps 1 and 2: act in all environments and collect a batch. The environments
        # are not reset, each continues from the state it has reached.
        batch, states = collect_batch(
            envs=envs,
            policy=policy,
            states=states,
            num_steps=training_config.num_steps,
            device=device,
        )

        # Step 3: score the states before and after each action
        with torch.no_grad():
            state_values = value_net(batch.states)  # (T, K)
            next_state_values = value_net(batch.next_states)  # (T, K)

        # Step 4: compute the advantages
        advantages = compute_gae(
            rewards=batch.rewards,
            values=state_values,
            next_values=next_state_values,
            terminated=batch.terminated,
            truncated=batch.truncated,
            gamma=training_config.gamma,
            gae_lambda=training_config.gae_lambda,
        )

        # Step 5: compute the critic's targets, y_t = A_t + V(s_t). V(s_t) must be the
        # prediction from step 3, which the advantages were computed with.
        value_targets = advantages + state_values

        # Step 6: update the actor
        policy_loss, entropy = update_policy(
            policy=policy,
            policy_optimizer=policy_optimizer,
            states=batch.states,
            actions=batch.actions,
            advantages=advantages,
            entropy_coef=training_config.entropy_coef,
            grad_clip_norm=training_config.grad_clip_norm,
        )

        # Step 7: update the critic
        value_loss = update_value_net(
            value_net=value_net,
            value_optimizer=value_optimizer,
            states=batch.states,
            value_targets=value_targets,
            grad_clip_norm=training_config.grad_clip_norm,
        )

        # Step 8: discard the batch. The next pass collects a new one, and only these
        # statistics are kept.
        tracker.add(batch)
        if (update + 1) % training_config.log_interval == 0 and tracker.episode_rewards:
            print(
                f"[Step {(update + 1) * steps_per_batch:8d}]  "
                f"episodes={len(tracker.episode_rewards):5d}  "
                f"avg25={np.mean(tracker.episode_rewards[-25:]):8.2f}  "
                f"policy_loss={policy_loss:8.2f}  value_loss={value_loss:9.2f}  "
                f"entropy={entropy:.3f}"
            )

    return tracker.episode_rewards, tracker.episode_lengths


@torch.no_grad()
def evaluate_policy(
    policy: PolicyNetwork, training_config: A2CTrainingConfig, device: torch.device
) -> float:
    """
    Run a few evaluation episodes, always taking the most likely action.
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
            action = int(policy(state_t).argmax().item())
            state, reward, terminated, truncated, _ = eval_env.step(action)
            total_reward += float(reward)

    eval_env.close()
    average_reward = total_reward / training_config.eval_episodes
    print(
        f"[Eval] mean reward over {training_config.eval_episodes} "
        f"episodes: {average_reward:.2f}"
    )
    return average_reward


def main() -> None:
    parser = argparse.ArgumentParser(description="Train A2C on LunarLander-v3")
    parser.add_argument("--seed", type=int, default=42)
    training_config = A2CTrainingConfig(seed=parser.parse_args().seed)

    # PyTorch draws the initial weights and the actions. The environments get their seeds
    # at their first reset, in the training function.
    torch.manual_seed(training_config.seed)

    # With networks this small, moving data to a Mac's GPU (MPS) costs more time than the
    # GPU saves, so a Mac trains on its CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device: ", device)

    # By default, the step after the end of an episode ignores its action and only
    # resets the environment. SAME_STEP resets at once, so every row of the batch is a
    # real step.
    envs = gym.make_vec(
        "LunarLander-v3",
        num_envs=training_config.num_envs,
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": AutoresetMode.SAME_STEP},
        continuous=False,
    )
    n_actions = int(envs.single_action_space.n)
    n_observations = envs.single_observation_space.shape[0]
    print(f"Number of possible actions: {n_actions}")
    print(f"Number of state observations: {n_observations}")

    policy = PolicyNetwork(n_observations, n_actions).to(device)
    value_net = ValueNetwork(n_observations).to(device)

    policy_optimizer = optim.RMSprop(
        policy.parameters(),
        lr=training_config.policy_learning_rate,
        alpha=training_config.rmsprop_alpha,
        eps=training_config.rmsprop_eps,
    )
    value_optimizer = optim.RMSprop(
        value_net.parameters(),
        lr=training_config.value_learning_rate,
        alpha=training_config.rmsprop_alpha,
        eps=training_config.rmsprop_eps,
    )

    episode_rewards, episode_lengths = train_a2c(
        training_config=training_config,
        device=device,
        envs=envs,
        policy=policy,
        value_net=value_net,
        policy_optimizer=policy_optimizer,
        value_optimizer=value_optimizer,
    )
    envs.close()

    evaluate_policy(policy, training_config, device)

    plot_training_statistics(
        episode_rewards=episode_rewards,
        episode_lengths=episode_lengths,
        title="Advantage Actor-Critic Training Results",
        save_path=str(
            Path(__file__).with_name("advantage_actor_critic_training_results.png")
        ),
        window=25,
        show=False,
    )

    # Only the actor is needed to act. The critic is a training aid.
    model_save_path = (
        REPOSITORY_FOLDER
        / "training_output_lunar_lander/discrete"
        / "advantage_actor_critic_lunar_lander/trained_a2c"
    )
    save_model_pytorch(policy, model_save_path)
    save_lunar_model_onnx(policy, model_save_path)


if __name__ == "__main__":
    main()
