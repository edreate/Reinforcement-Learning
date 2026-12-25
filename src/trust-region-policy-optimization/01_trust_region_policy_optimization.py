"""Trust Region Policy Optimization (TRPO) on LunarLander-v3.

uv run python src/trust-region-policy-optimization/01_trust_region_policy_optimization.py
"""

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from gymnasium.vector import AutoresetMode
from numpy.typing import NDArray
from torch.distributions import Categorical, kl_divergence
from torch.nn.utils import parameters_to_vector, vector_to_parameters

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


def surrogate_function(
    policy: PolicyNetwork,
    states: torch.Tensor,
    actions: torch.Tensor,
    advantages: torch.Tensor,
    old_log_probs: torch.Tensor,
) -> torch.Tensor:
    """J_sur(theta) = mean(rho_t * A_t), with rho_t = pi(a_t | s_t) / pi_old(a_t | s_t).

    Shapes:
        states:        (T, K, n_observations)
        actions:       (T, K) int64
        advantages:    (T, K), fixed numbers without a gradient
        old_log_probs: (T, K), log pi_old(a_t | s_t), also without a gradient
        returns:       scalar, the predicted gain per step
    """
    log_probs = policy.distribution(states).log_prob(actions)  # (T, K)
    # Dividing two probabilities is the same as subtracting their logarithms
    probability_ratios = torch.exp(log_probs - old_log_probs)  # rho_t
    return (probability_ratios * advantages).mean()


def mean_kl_divergence(
    policy: PolicyNetwork, states: torch.Tensor, old_distribution: Categorical
) -> torch.Tensor:
    """The KL divergence from the old policy to `policy`, averaged over the states."""
    # The order matters: the old policy comes first, because it chose the actions
    return kl_divergence(old_distribution, policy.distribution(states)).mean()


def flat_gradient(
    output: torch.Tensor, policy: PolicyNetwork, *, create_graph: bool = False
) -> torch.Tensor:
    """The gradient of a scalar with respect to all n weights of the policy, (n,)."""
    gradients = torch.autograd.grad(
        output, list(policy.parameters()), create_graph=create_graph
    )
    return torch.cat([gradient.reshape(-1) for gradient in gradients])


def fisher_vector_product(
    policy: PolicyNetwork,
    states: torch.Tensor,
    old_distribution: Categorical,
    vector: torch.Tensor,
    damping: float,
) -> torch.Tensor:
    """F v + damping * v, without building F. `vector` and the result are (n,).

    The policy must still have its old weights, because F belongs to them.
    """
    mean_kl = mean_kl_divergence(policy, states, old_distribution)
    # create_graph makes it possible to differentiate this gradient once more
    kl_gradient = flat_gradient(mean_kl, policy, create_graph=True)
    return flat_gradient(kl_gradient @ vector, policy) + damping * vector


def conjugate_gradient(
    multiply_by_fisher: Callable[[torch.Tensor], torch.Tensor],
    policy_gradient: torch.Tensor,
    max_rounds: int,
) -> torch.Tensor:
    """Solve F x = g for x, using only products F v. All vectors are (n,)."""
    solution = torch.zeros_like(policy_gradient)  # x
    error = policy_gradient  # e = g - F x, which is g as long as x is 0
    direction = error  # v
    squared_error = error @ error

    for _ in range(max_rounds):
        # Solved. Once the error is 0, another round would divide 0 by 0.
        if squared_error < 1e-10:
            break
        fisher_direction = multiply_by_fisher(direction)  # F v
        # Go along v as far as it helps
        distance = squared_error / (direction @ fisher_direction)
        solution = solution + distance * direction
        error = error - distance * fisher_direction
        # Follow the error that is left, corrected so that the next round does not undo
        # the progress of the earlier ones
        new_squared_error = error @ error
        direction = error + new_squared_error / squared_error * direction
        squared_error = new_squared_error
    return solution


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


# The settings of RL Baselines3 Zoo for TRPO on LunarLander-v3:
# https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/trpo.yml
# What it does not list is the default of SB3-Contrib, whose TRPO it trains:
# https://github.com/Stable-Baselines-Team/stable-baselines3-contrib/blob/master/sb3_contrib/trpo/trpo.py
# Only num_envs and total_timesteps are tuned here. The Zoo uses 2 environments and
# 200,000 steps. The seed, the logging and the evaluation episodes are our own.
#
# Three details differ from SB3-Contrib. We put the old policy first in the KL
# divergence, as in the TRPO paper, where SB3-Contrib puts the new one first. We start
# the conjugate gradient method at 0 instead of tiny random numbers. And we keep
# PyTorch's initial weights instead of orthogonal ones.
@dataclass
class TRPOTrainingConfig:
    seed: int = 42
    total_timesteps: int = 3_000_000  # all environments together
    num_envs: int = 16  # K
    num_steps: int = 512  # T, so a batch has 16 * 512 = 8,192 steps
    gamma: float = 0.99
    gae_lambda: float = 0.98
    # The actor's update. It has no learning rate.
    kl_limit: float = 0.01  # delta
    # The lesson says about 10, as in the TRPO paper. 15 is the default of SB3-Contrib,
    # which the other settings were tuned with. The extra rounds take a little more time
    # and make the answer more exact.
    conjugate_gradient_rounds: int = 15
    damping: float = 0.01
    shrink_factor: float = 0.8  # kappa
    line_search_tries: int = 10
    # The critic's update
    value_learning_rate: float = 1e-3
    value_epochs: int = 15  # passes over the batch
    value_minibatch_size: int = 128  # so 15 * 8,192 / 128 = 960 gradient steps
    log_interval: int = 10  # updates between two printed lines
    eval_episodes: int = 100


@torch.no_grad()
def line_search(
    *,
    policy: PolicyNetwork,
    states: torch.Tensor,
    actions: torch.Tensor,
    advantages: torch.Tensor,
    old_distribution: Categorical,
    full_step: torch.Tensor,
    kl_limit: float,
    shrink_factor: float,
    line_search_tries: int,
) -> tuple[bool, float, float]:
    """Move the policy by the first step that passes both checks, or not at all.

    Returns whether a step was accepted, the gain in the surrogate and the KL divergence.
    """
    old_weights = parameters_to_vector(policy.parameters())  # theta_old, (n,)
    old_log_probs = old_distribution.log_prob(actions)  # (T, K)
    old_surrogate = surrogate_function(
        policy, states, actions, advantages, old_log_probs
    )

    for j in range(line_search_tries):
        # The full step is eta * x, and try j shortens it by the factor kappa^j
        new_weights = old_weights + shrink_factor**j * full_step
        vector_to_parameters(new_weights, policy.parameters())

        surrogate = surrogate_function(
            policy, states, actions, advantages, old_log_probs
        )
        mean_kl = mean_kl_divergence(policy, states, old_distribution)
        if mean_kl <= kl_limit and surrogate > old_surrogate:
            return True, (surrogate - old_surrogate).item(), mean_kl.item()

    # No try passed, so the policy stays as it was
    vector_to_parameters(old_weights, policy.parameters())
    return False, 0.0, 0.0


def update_policy(
    *,
    policy: PolicyNetwork,
    states: torch.Tensor,
    actions: torch.Tensor,
    advantages: torch.Tensor,
    kl_limit: float,
    conjugate_gradient_rounds: int,
    damping: float,
    shrink_factor: float,
    line_search_tries: int,
) -> tuple[bool, float, float]:
    """Steps 4 to 6 for the actor. Returns the result of the line search."""
    # The policy has not changed since it collected the batch, so it is the old policy
    with torch.no_grad():
        old_distribution = policy.distribution(states)
        old_log_probs = old_distribution.log_prob(actions)  # (T, K)

    # Step 4: compute the policy gradient g
    surrogate = surrogate_function(policy, states, actions, advantages, old_log_probs)
    policy_gradient = flat_gradient(surrogate, policy)

    # Step 5: compute the natural gradient x, which solves F x = g
    def multiply_by_fisher(vector: torch.Tensor) -> torch.Tensor:
        return fisher_vector_product(policy, states, old_distribution, vector, damping)

    natural_gradient = conjugate_gradient(
        multiply_by_fisher, policy_gradient, conjugate_gradient_rounds
    )

    # Step 6: search for the step, starting with the full step eta * x
    curvature = natural_gradient @ multiply_by_fisher(natural_gradient)  # x^T F x
    # Without a gradient, x is 0. The minimum keeps eta finite, so the step is 0 as well.
    step_size = torch.sqrt(2.0 * kl_limit / curvature.clamp(min=1e-30))  # eta
    return line_search(
        policy=policy,
        states=states,
        actions=actions,
        advantages=advantages,
        old_distribution=old_distribution,
        full_step=step_size * natural_gradient,
        kl_limit=kl_limit,
        shrink_factor=shrink_factor,
        line_search_tries=line_search_tries,
    )


def value_loss_function(
    value_net: ValueNetwork, states: torch.Tensor, value_targets: torch.Tensor
) -> torch.Tensor:
    """L(phi) = mean((V(s_t) - y_t)^2).

    Shapes:
        states:        (B, n_observations)
        value_targets: (B,), the targets y_t, fixed numbers without a gradient
        returns:       scalar loss
    """
    return nn.functional.mse_loss(value_net(states), value_targets)


def update_value_net(
    *,
    value_net: ValueNetwork,
    value_optimizer: optim.Optimizer,
    states: torch.Tensor,
    value_targets: torch.Tensor,
    value_epochs: int,
    value_minibatch_size: int,
) -> float:
    """Several passes over the batch in random minibatches. Returns the mean loss."""
    states = states.flatten(0, 1)  # (T, K, n_observations) -> (N, n_observations)
    value_targets = value_targets.flatten()  # (T, K) -> (N,)
    losses = []
    for _ in range(value_epochs):
        shuffled = torch.randperm(len(states), device=states.device)
        for indices in shuffled.split(value_minibatch_size):
            loss = value_loss_function(
                value_net, states[indices], value_targets[indices]
            )
            value_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            value_optimizer.step()
            losses.append(loss.item())
    return float(np.mean(losses))


def train_trpo(
    *,
    training_config: TRPOTrainingConfig,
    device: torch.device,
    envs: gym.vector.VectorEnv,
    policy: PolicyNetwork,
    value_net: ValueNetwork,
    value_optimizer: optim.Optimizer,
) -> tuple[list[float], list[int]]:
    """Train both networks in place. Returns the reward and length of every episode."""
    tracker = EpisodeTracker(envs.num_envs)
    steps_per_batch = envs.num_envs * training_config.num_steps  # N = K * T
    n_updates = training_config.total_timesteps // steps_per_batch
    n_accepted = 0

    # Every environment gets its own seed here. Later resets continue from it.
    states, _ = envs.reset(seed=training_config.seed)

    for update in range(n_updates):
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

        # Step 3: compute the advantages and the critic's targets, y_t = A_t + V(s_t)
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

        # The actor gets normalized advantages, as in SB3-Contrib. Subtracting the mean
        # removes an error that all of them share, for example from a critic that still
        # predicts too much everywhere. Dividing does not change the step, because eta
        # makes up for it.
        normalized_advantages = (advantages - advantages.mean()) / (
            advantages.std() + 1e-8
        )

        # Steps 4 to 6: update the actor, or keep it if the line search fails
        accepted, surrogate_gain, mean_kl = update_policy(
            policy=policy,
            states=batch.states,
            actions=batch.actions,
            advantages=normalized_advantages,
            kl_limit=training_config.kl_limit,
            conjugate_gradient_rounds=training_config.conjugate_gradient_rounds,
            damping=training_config.damping,
            shrink_factor=training_config.shrink_factor,
            line_search_tries=training_config.line_search_tries,
        )
        n_accepted += accepted

        # Step 7: update the critic
        value_loss = update_value_net(
            value_net=value_net,
            value_optimizer=value_optimizer,
            states=batch.states,
            value_targets=value_targets,
            value_epochs=training_config.value_epochs,
            value_minibatch_size=training_config.value_minibatch_size,
        )

        # Step 8: discard the batch. The next pass collects a new one, and only these
        # statistics are kept.
        tracker.add(batch)
        if (update + 1) % training_config.log_interval == 0 and tracker.episode_rewards:
            with torch.no_grad():
                entropy = policy.distribution(batch.states).entropy().mean().item()
            print(
                f"[Step {(update + 1) * steps_per_batch:8d}]  "
                f"episodes={len(tracker.episode_rewards):5d}  "
                f"avg25={np.mean(tracker.episode_rewards[-25:]):8.2f}  "
                f"surrogate_gain={surrogate_gain:.4f}  kl={mean_kl:.4f}  "
                f"accepted={n_accepted}/{update + 1}  "
                f"value_loss={value_loss:9.2f}  entropy={entropy:.3f}"
            )

    return tracker.episode_rewards, tracker.episode_lengths


@torch.no_grad()
def evaluate_policy(
    policy: PolicyNetwork, training_config: TRPOTrainingConfig, device: torch.device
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
    parser = argparse.ArgumentParser(description="Train TRPO on LunarLander-v3")
    parser.add_argument("--seed", type=int, default=42)
    training_config = TRPOTrainingConfig(seed=parser.parse_args().seed)

    # PyTorch draws the initial weights, the actions and the critic's minibatches. The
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

    # Only the critic has an optimizer. TRPO computes the actor's step itself.
    value_optimizer = optim.Adam(
        value_net.parameters(),
        lr=training_config.value_learning_rate,
        eps=1e-5,  # as in Stable-Baselines3, PyTorch's default is 1e-8
    )

    episode_rewards, episode_lengths = train_trpo(
        training_config=training_config,
        device=device,
        envs=envs,
        policy=policy,
        value_net=value_net,
        value_optimizer=value_optimizer,
    )
    envs.close()

    evaluate_policy(policy, training_config, device)

    plot_training_statistics(
        episode_rewards=episode_rewards,
        episode_lengths=episode_lengths,
        title="Trust Region Policy Optimization Training Results",
        save_path=str(
            Path(__file__).with_name(
                "trust_region_policy_optimization_training_results.png"
            )
        ),
        window=25,
        show=False,
    )

    # Only the actor is needed to act. The critic is a training aid.
    model_save_path = (
        REPOSITORY_FOLDER
        / "training_output_lunar_lander/discrete"
        / "trust_region_policy_optimization_lunar_lander/trained_trpo"
    )
    save_model_pytorch(policy, model_save_path)
    save_lunar_model_onnx(policy, model_save_path)


if __name__ == "__main__":
    main()
