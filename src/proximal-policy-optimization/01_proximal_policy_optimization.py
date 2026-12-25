"""Proximal Policy Optimization (PPO) on LunarLander-v3.

uv run python src/proximal-policy-optimization/01_proximal_policy_optimization.py
"""

import argparse
import sys
from collections.abc import Iterator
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
    old_log_probs: torch.Tensor  # (T, K), log pi_old(a_t | s_t)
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
        distribution = policy.distribution(states_t)
        actions_t = distribution.sample()  # (K,)
        actions = actions_t.cpu().numpy()
        # This policy is the old policy once the updates begin. Its log-probabilities
        # are stored now, as fixed numbers without a gradient.
        old_log_probs = distribution.log_prob(actions_t).cpu().numpy()  # (K,)
        next_states, rewards, terminated, truncated, infos = envs.step(actions)
        reached = reached_states(next_states, terminated | truncated, infos)

        steps.append(
            (
                states,
                actions,
                old_log_probs,
                rewards,
                reached,
                terminated,
                truncated,
            )
        )
        states = next_states

    def stack(arrays: tuple[NDArray, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.as_tensor(np.stack(arrays), dtype=dtype, device=device)

    columns = list(zip(*steps, strict=True))
    batch = Batch(
        states=stack(columns[0], torch.float32),
        actions=stack(columns[1], torch.long),
        old_log_probs=stack(columns[2], torch.float32),
        rewards=stack(columns[3], torch.float32),
        next_states=stack(columns[4], torch.float32),
        terminated=stack(columns[5], torch.float32),
        truncated=stack(columns[6], torch.float32),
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
    """A_t = td_error_t + gamma * lambda * A_{t+1}, backwards through the batch.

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


def clipped_surrogate_function(
    probability_ratios: torch.Tensor, advantages: torch.Tensor, clip_coef: float
) -> torch.Tensor:
    """J_clip(theta) = mean(min(rho_t * A_t, clip(rho_t, 1 - eps, 1 + eps) * A_t)).

    Shapes:
        probability_ratios: (M,), rho_t = pi(a_t | s_t) / pi_old(a_t | s_t)
        advantages:         (M,), fixed numbers without a gradient
        returns:            scalar
    """
    clipped_ratios = probability_ratios.clamp(1.0 - clip_coef, 1.0 + clip_coef)
    # Clipping alone would also remove the gradient where the ratio has moved the wrong
    # way. There the original part is the smaller one, so the minimum keeps it.
    return torch.min(probability_ratios * advantages, clipped_ratios * advantages).mean()


def approximate_kl_divergence(probability_ratios: torch.Tensor) -> torch.Tensor:
    """Estimate the KL divergence from the old policy to the current one.

    It uses only the actions that were taken: mean(rho_t - 1 - log(rho_t)), where
    `probability_ratios` are the rho_t, (M,).
    """
    # The KL divergence is the average of -log(rho_t) over the old policy's actions. The
    # average of rho_t - 1 is 0, so adding it changes nothing on average, but the
    # estimate varies less and is never negative: http://joschu.net/blog/kl-approx.html
    return (probability_ratios - 1.0 - probability_ratios.log()).mean()


def draw_minibatches(
    *, n_steps: int, minibatch_size: int, update_epochs: int, device: torch.device
) -> Iterator[torch.Tensor]:
    """The indices of one minibatch after another, (M,), for all epochs."""
    for _ in range(update_epochs):
        # A new order for every epoch, in which every step of the batch comes up once
        shuffled = torch.randperm(n_steps, device=device)
        yield from shuffled.split(minibatch_size)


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


# The settings of RL Baselines3 Zoo for PPO on LunarLander-v3:
# https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml
# What it does not list is the default of Stable-Baselines3:
# https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/ppo/ppo.py
# The number of steps is tuned here: the Zoo's 1 million already pass, 2 million give a
# better and steadier policy. The seed, the logging and the number of evaluation episodes
# are our own, too. Everything else is as listed there.
#
# Stable-Baselines3 minimizes the sum of both losses with one optimizer, and so needs a
# weight for the critic's loss and clips both gradients together. Our networks have an
# optimizer each, so there is no weight, and each gradient is clipped on its own. We
# also keep PyTorch's initial weights instead of orthogonal ones.
@dataclass
class PPOTrainingConfig:
    seed: int = 42
    total_timesteps: int = 2_000_000  # all environments together, the Zoo uses 1 million
    num_envs: int = 16  # K
    num_steps: int = 1024  # T, so a batch has N = 16 * 1,024 = 16,384 steps
    gamma: float = 0.999
    gae_lambda: float = 0.98
    # M, so an epoch has 16,384 / 64 = 256 minibatches. Choose a divisor of N: a last
    # minibatch with a single step could not be normalized.
    minibatch_size: int = 64
    update_epochs: int = 4  # so 4 * 256 = 1,024 gradient steps per batch
    clip_coef: float = 0.2  # epsilon
    entropy_coef: float = 0.01  # beta
    learning_rate: float = 3e-4  # of both networks
    grad_clip_norm: float = 0.5
    # Early stopping: end the updates on a batch once the approximate KL divergence is
    # above this value. The settings above do not use it. Spinning Up stops at 0.015,
    # but measures 4,000 steps at once. With only M = 64, choose a higher value.
    kl_threshold: float | None = None
    log_interval: int = 1  # batches between two printed lines
    eval_episodes: int = 100


def policy_loss_function(
    policy: PolicyNetwork,
    states: torch.Tensor,
    actions: torch.Tensor,
    advantages: torch.Tensor,
    old_log_probs: torch.Tensor,
    clip_coef: float,
    entropy_coef: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """L(theta) = -(J_clip(theta) + beta * mean(H(pi(. | s_t)))).

    Shapes:
        states:        (M, n_observations)
        actions:       (M,) int64
        advantages:    (M,), fixed numbers without a gradient
        old_log_probs: (M,), log pi_old(a_t | s_t), also without a gradient
        returns:       scalar loss, ratios rho_t (M,), scalar mean entropy
    """
    # Step 5: compute the ratios. Dividing two probabilities is the same as subtracting
    # their logarithms.
    distribution = policy.distribution(states)
    log_probs = distribution.log_prob(actions)  # (M,)
    probability_ratios = torch.exp(log_probs - old_log_probs)  # rho_t

    surrogate = clipped_surrogate_function(probability_ratios, advantages, clip_coef)
    entropy = distribution.entropy().mean()
    # Optimizers minimize, so the minus sign turns their descent into ascent
    loss = -(surrogate + entropy_coef * entropy)
    return loss, probability_ratios, entropy


def update_policy(
    *,
    policy: PolicyNetwork,
    policy_optimizer: optim.Optimizer,
    states: torch.Tensor,
    actions: torch.Tensor,
    advantages: torch.Tensor,
    old_log_probs: torch.Tensor,
    clip_coef: float,
    entropy_coef: float,
    grad_clip_norm: float,
    kl_threshold: float | None,
) -> tuple[bool, tuple[float, float, float]]:
    """Steps 5 and 6: one gradient step for the actor, unless it has moved too far.

    Returns whether the step was taken, and three values from before it: the approximate
    KL divergence, the share of ratios outside the clip range, and the mean entropy.
    """
    loss, probability_ratios, entropy = policy_loss_function(
        policy, states, actions, advantages, old_log_probs, clip_coef, entropy_coef
    )
    with torch.no_grad():
        approximate_kl = approximate_kl_divergence(probability_ratios).item()
        outside_range = (probability_ratios - 1.0).abs() > clip_coef
        clipped_share = outside_range.float().mean().item()
    statistics = (approximate_kl, clipped_share, entropy.item())

    if kl_threshold is not None and approximate_kl > kl_threshold:
        return False, statistics

    # Step 6: update the actor
    policy_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), grad_clip_norm)
    policy_optimizer.step()
    return True, statistics


def value_loss_function(
    value_net: ValueNetwork, states: torch.Tensor, value_targets: torch.Tensor
) -> torch.Tensor:
    """L(phi) = mean((V(s_t) - y_t)^2).

    Shapes:
        states:        (M, n_observations)
        value_targets: (M,), the targets y_t, fixed numbers without a gradient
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
    """Step 7: one gradient step for the critic."""
    loss = value_loss_function(value_net, states, value_targets)
    value_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(value_net.parameters(), grad_clip_norm)
    value_optimizer.step()
    return loss.item()


def ppo_update(
    *,
    policy: PolicyNetwork,
    value_net: ValueNetwork,
    policy_optimizer: optim.Optimizer,
    value_optimizer: optim.Optimizer,
    batch: Batch,
    advantages: torch.Tensor,
    value_targets: torch.Tensor,
    training_config: PPOTrainingConfig,
) -> dict[str, float]:
    """Steps 4 to 8: several epochs of minibatch updates on one batch.

    `advantages` and `value_targets` are (T, K). Returns statistics for the log.
    """
    # (T, K, ...) -> (N, ...). The steps can now be shuffled, because the advantages
    # already contain everything that depends on their order.
    states = batch.states.flatten(0, 1)
    actions = batch.actions.flatten()
    old_log_probs = batch.old_log_probs.flatten()
    advantages = advantages.flatten()
    value_targets = value_targets.flatten()

    policy_statistics = []
    value_losses = []
    # Steps 4 and 8: draw one minibatch after another, until all epochs are done
    for indices in draw_minibatches(
        n_steps=len(states),
        minibatch_size=training_config.minibatch_size,
        update_epochs=training_config.update_epochs,
        device=states.device,
    ):
        # Normalized for the actor only, as in Stable-Baselines3. The advantages then
        # have the same scale whatever the size of the rewards, and so entropy_coef
        # keeps its weight beside them.
        minibatch_advantages = advantages[indices]
        normalized_advantages = (minibatch_advantages - minibatch_advantages.mean()) / (
            minibatch_advantages.std() + 1e-8
        )

        # Steps 5 and 6: compute the ratios and update the actor
        updated, statistics = update_policy(
            policy=policy,
            policy_optimizer=policy_optimizer,
            states=states[indices],
            actions=actions[indices],
            advantages=normalized_advantages,
            old_log_probs=old_log_probs[indices],
            clip_coef=training_config.clip_coef,
            entropy_coef=training_config.entropy_coef,
            grad_clip_norm=training_config.grad_clip_norm,
            kl_threshold=training_config.kl_threshold,
        )
        policy_statistics.append(statistics)
        if not updated:
            break  # Early stopping: the rest of this batch is skipped

        # Step 7: update the critic
        value_loss = update_value_net(
            value_net=value_net,
            value_optimizer=value_optimizer,
            states=states[indices],
            value_targets=value_targets[indices],
            grad_clip_norm=training_config.grad_clip_norm,
        )
        value_losses.append(value_loss)

    # Averages over as many minibatches as one epoch has, counted from the end. A single
    # minibatch is noisy, and at the start the KL divergence is still close to 0.
    minibatches_per_epoch = len(states) // training_config.minibatch_size
    approximate_kl, clipped_share, entropy = np.mean(
        policy_statistics[-minibatches_per_epoch:], axis=0
    )
    return {
        "gradient_steps": len(value_losses),
        "approximate_kl": float(approximate_kl),
        "clipped_share": float(clipped_share),
        "entropy": float(entropy),
        "value_loss": float(np.mean(value_losses[-minibatches_per_epoch:])),
    }


def train_ppo(
    *,
    training_config: PPOTrainingConfig,
    device: torch.device,
    envs: gym.vector.VectorEnv,
    policy: PolicyNetwork,
    value_net: ValueNetwork,
    policy_optimizer: optim.Optimizer,
    value_optimizer: optim.Optimizer,
) -> tuple[list[float], list[int]]:
    """Train both networks in place. Returns the reward and length of every episode."""
    tracker = EpisodeTracker(envs.num_envs)
    steps_per_batch = envs.num_envs * training_config.num_steps  # N = K * T
    n_batches = training_config.total_timesteps // steps_per_batch

    # Every environment gets its own seed here. Later resets continue from it.
    states, _ = envs.reset(seed=training_config.seed)

    for batch_number in range(1, n_batches + 1):
        # Step 1: collect a batch. The environments are not reset, each continues from
        # the state it has reached.
        batch, states = collect_batch(
            envs=envs,
            policy=policy,
            states=states,
            num_steps=training_config.num_steps,
            device=device,
        )

        # Step 2: score the states before and after each action
        with torch.no_grad():
            state_values = value_net(batch.states)  # (T, K)
            next_state_values = value_net(batch.next_states)  # (T, K)

        # Step 3: compute the advantages and the critic's targets, y_t = A_t + V(s_t).
        # Both stay fixed during all updates on this batch.
        advantages = compute_gae(
            rewards=batch.rewards,
            values=state_values,
            next_values=next_state_values,
            terminated=batch.terminated,
            truncated=batch.truncated,
            gamma=training_config.gamma,
            gae_lambda=training_config.gae_lambda,
        )
        value_targets = advantages + state_values

        # Steps 4 to 8: go over the batch several times in minibatches
        statistics = ppo_update(
            policy=policy,
            value_net=value_net,
            policy_optimizer=policy_optimizer,
            value_optimizer=value_optimizer,
            batch=batch,
            advantages=advantages,
            value_targets=value_targets,
            training_config=training_config,
        )

        # Step 9: discard the batch. The next pass collects a new one, and only these
        # statistics are kept.
        tracker.add(batch)
        if batch_number % training_config.log_interval == 0 and tracker.episode_rewards:
            print(
                f"[Step {batch_number * steps_per_batch:7d}]  "
                f"episodes={len(tracker.episode_rewards):5d}  "
                f"avg25={np.mean(tracker.episode_rewards[-25:]):8.2f}  "
                f"gradient_steps={statistics['gradient_steps']:4d}  "
                f"kl={statistics['approximate_kl']:.4f}  "
                f"clipped={statistics['clipped_share']:4.0%}  "
                f"value_loss={statistics['value_loss']:9.2f}  "
                f"entropy={statistics['entropy']:.3f}"
            )

    return tracker.episode_rewards, tracker.episode_lengths


@torch.no_grad()
def evaluate_policy(
    policy: PolicyNetwork, training_config: PPOTrainingConfig, device: torch.device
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
    parser = argparse.ArgumentParser(description="Train PPO on LunarLander-v3")
    parser.add_argument("--seed", type=int, default=42)
    training_config = PPOTrainingConfig(seed=parser.parse_args().seed)

    # PyTorch draws the initial weights, the actions and the minibatches. The
    # environments get their seeds at their first reset, in the training function.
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

    # eps is the value of Stable-Baselines3. PyTorch's default is 1e-8.
    policy_optimizer = optim.Adam(
        policy.parameters(), lr=training_config.learning_rate, eps=1e-5
    )
    value_optimizer = optim.Adam(
        value_net.parameters(), lr=training_config.learning_rate, eps=1e-5
    )

    episode_rewards, episode_lengths = train_ppo(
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
        title="Proximal Policy Optimization Training Results",
        save_path=str(
            Path(__file__).with_name("proximal_policy_optimization_training_results.png")
        ),
        window=25,
        show=False,
    )

    # Only the actor is needed to act. The critic is a training aid.
    model_save_path = (
        REPOSITORY_FOLDER
        / "training_output_lunar_lander/discrete"
        / "proximal_policy_optimization_lunar_lander/trained_ppo"
    )
    save_model_pytorch(policy, model_save_path)
    save_lunar_model_onnx(policy, model_save_path)


if __name__ == "__main__":
    main()
