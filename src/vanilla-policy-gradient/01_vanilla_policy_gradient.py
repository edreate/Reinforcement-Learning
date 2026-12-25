"""REINFORCE and Vanilla Policy Gradient (VPG) on LunarLander-v3.

One setting, the action score, switches between the algorithms:
    advantage     Vanilla Policy Gradient (default)
    reward_to_go  REINFORCE
    full_return   REINFORCE with the return of the whole episode for every step

uv run python src/vanilla-policy-gradient/01_vanilla_policy_gradient.py
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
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
    The critic: an MLP that predicts the return V(s) that follows a state.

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
        # Without the squeeze, (B, 1) values minus (B,) returns would give (B, B)
        return self.net(states).squeeze(-1)  # (B,)


@dataclass
class Episode:
    """One complete episode of T steps."""

    states: torch.Tensor  # (T, n_observations)
    actions: torch.Tensor  # (T,) int64
    rewards: torch.Tensor  # (T,)
    last_state: torch.Tensor  # (n_observations,), reached by the last action
    terminated: bool  # False if the time limit cut the episode short


@torch.no_grad()
def collect_episode(
    env: gym.Env, policy: PolicyNetwork, device: torch.device
) -> Episode:
    """Run the policy for one complete episode, drawing every action from it."""
    states, actions, rewards = [], [], []
    state, _ = env.reset()
    terminated = truncated = False

    while not (terminated or truncated):
        state_t = torch.as_tensor(state, dtype=torch.float32, device=device)
        action = int(policy.distribution(state_t).sample().item())
        next_state, reward, terminated, truncated, _ = env.step(action)

        states.append(state)
        actions.append(action)
        rewards.append(float(reward))
        state = next_state

    return Episode(
        states=torch.as_tensor(np.stack(states), dtype=torch.float32, device=device),
        actions=torch.as_tensor(actions, dtype=torch.long, device=device),
        rewards=torch.as_tensor(rewards, dtype=torch.float32, device=device),
        last_state=torch.as_tensor(state, dtype=torch.float32, device=device),
        terminated=terminated,
    )


def collect_episodes(
    env: gym.Env, policy: PolicyNetwork, min_steps: int, device: torch.device
) -> list[Episode]:
    """Collect complete episodes until they have at least `min_steps` steps together."""
    episodes = []
    n_steps = 0
    while n_steps < min_steps:
        episode = collect_episode(env, policy, device)
        episodes.append(episode)
        n_steps += len(episode.rewards)
    return episodes


@torch.no_grad()
def value_after_last_step(episode: Episode, value_net: ValueNetwork) -> torch.Tensor:
    """The value of the state in which the episode stopped, a scalar."""
    if episode.terminated:
        return torch.zeros((), device=episode.rewards.device)
    # The time limit stopped the episode, not the environment, so more rewards would
    # have followed. The critic estimates them.
    return value_net(episode.last_state)


def compute_returns(
    rewards: torch.Tensor, last_value: torch.Tensor, gamma: float
) -> torch.Tensor:
    """G_t = r_t + gamma * G_{t+1}, backwards through one episode.

    Shapes:
        rewards:    (T,)
        last_value: scalar, the value after the last step
        returns:    (T,)
    """
    returns = torch.zeros_like(rewards)
    next_return = last_value
    for t in reversed(range(len(rewards))):
        next_return = rewards[t] + gamma * next_return
        returns[t] = next_return
    return returns


ActionScore = Literal["full_return", "reward_to_go", "advantage"]


def compute_action_scores(
    returns_per_episode: list[torch.Tensor],
    state_values: torch.Tensor,
    action_score: ActionScore,
) -> torch.Tensor:
    """The number that multiplies the gradient of log pi(a_t | s_t) for each step.

    Shapes:
        returns_per_episode: one (T,) tensor per episode, N steps in total
        state_values:        (N,)
        returns:             (N,)
    """
    if action_score == "full_return":
        # REINFORCE: every step of an episode gets G_0
        return torch.cat(
            [returns[0].expand_as(returns) for returns in returns_per_episode]
        )

    returns_to_go = torch.cat(returns_per_episode)  # G_t
    if action_score == "reward_to_go":
        return returns_to_go
    if action_score == "advantage":
        return returns_to_go - state_values  # A_t = G_t - V(s_t)
    raise ValueError(f"Unknown action score: {action_score}")


# The numbers come from OpenAI Spinning Up's VPG:
# https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/vpg/vpg.py
# `total_timesteps` is the length of its benchmark runs, because the default of 200,000
# steps allows only 50 actor updates:
# https://spinningup.openai.com/en/latest/spinningup/bench.html
# Only `policy_learning_rate` is tuned for Lunar Lander: at Spinning Up's 3e-4 the lander
# learns no more than hovering in 3 million steps. The seed and the number of evaluation
# episodes are our own. Spinning Up also smooths (GAE) and normalizes the advantages,
# which this script leaves out.
@dataclass
class VPGTrainingConfig:
    seed: int = 42
    action_score: ActionScore = "advantage"
    total_timesteps: int = 3_000_000
    steps_per_update: int = 4_000  # a minimum, because the last episode is completed
    gamma: float = 0.99
    policy_learning_rate: float = 3e-3  # Spinning Up: 3e-4
    value_learning_rate: float = 1e-3
    value_updates: int = 80  # gradient steps of the critic per batch
    eval_episodes: int = 100


# REINFORCE needs two more tuned values. Its scores have no baseline, so its gradient is
# noisier. Batches four times as large reduce the noise, and more steps make up for the
# fewer updates.
REINFORCE_SETTINGS = {"steps_per_update": 16_000, "total_timesteps": 8_000_000}


def policy_loss_function(
    policy: PolicyNetwork,
    states: torch.Tensor,
    actions: torch.Tensor,
    action_scores: torch.Tensor,
) -> torch.Tensor:
    """L(theta) = -mean(log pi(a_t | s_t) * score_t).

    Shapes:
        states:        (N, n_observations)
        actions:       (N,) int64
        action_scores: (N,), fixed numbers without a gradient
        returns:       scalar loss
    """
    log_probs = policy.distribution(states).log_prob(actions)  # (N,)
    # Optimizers minimize, so the minus sign turns their descent into ascent
    return -(log_probs * action_scores).mean()


def update_policy(
    *,
    policy: PolicyNetwork,
    policy_optimizer: optim.Optimizer,
    states: torch.Tensor,
    actions: torch.Tensor,
    action_scores: torch.Tensor,
) -> float:
    """One gradient step for the actor. A second one would need new episodes."""
    loss = policy_loss_function(policy, states, actions, action_scores)
    policy_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    policy_optimizer.step()
    return loss.item()


def value_loss_function(
    value_net: ValueNetwork, states: torch.Tensor, returns: torch.Tensor
) -> torch.Tensor:
    """L(phi) = mean((V(s_t) - G_t)^2).

    Shapes:
        states:  (N, n_observations)
        returns: (N,), the targets G_t
        output:  scalar loss
    """
    return nn.functional.mse_loss(value_net(states), returns)


def update_value_net(
    *,
    value_net: ValueNetwork,
    value_optimizer: optim.Optimizer,
    states: torch.Tensor,
    returns: torch.Tensor,
    value_updates: int,
) -> float:
    """Several gradient steps for the critic, returns the loss of the last one."""
    for _ in range(value_updates):
        loss = value_loss_function(value_net, states, returns)
        value_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        value_optimizer.step()
    return loss.item()


def train_vpg(
    *,
    training_config: VPGTrainingConfig,
    device: torch.device,
    env: gym.Env,
    policy: PolicyNetwork,
    value_net: ValueNetwork,
    policy_optimizer: optim.Optimizer,
    value_optimizer: optim.Optimizer,
) -> tuple[list[float], list[int]]:
    """Train both networks in place. Returns the reward and length of every episode."""
    episode_rewards: list[float] = []
    episode_lengths: list[int] = []

    while sum(episode_lengths) < training_config.total_timesteps:
        # Step 1: collect complete episodes with the current policy
        episodes = collect_episodes(
            env, policy, training_config.steps_per_update, device
        )
        states = torch.cat([episode.states for episode in episodes])
        actions = torch.cat([episode.actions for episode in episodes])

        # Step 2: compute the returns, one episode at a time
        returns_per_episode = [
            compute_returns(
                rewards=episode.rewards,
                last_value=value_after_last_step(episode, value_net),
                gamma=training_config.gamma,
            )
            for episode in episodes
        ]

        # Step 3: score the states
        with torch.no_grad():
            state_values = value_net(states)  # (N,)
            entropy = policy.distribution(states).entropy().mean().item()

        # Step 4: compute the advantages, or the simpler score chosen in the config.
        # This comes before step 6, so the critic has not seen these returns yet.
        action_scores = compute_action_scores(
            returns_per_episode, state_values, training_config.action_score
        )

        # Step 5: update the actor
        policy_loss = update_policy(
            policy=policy,
            policy_optimizer=policy_optimizer,
            states=states,
            actions=actions,
            action_scores=action_scores,
        )

        # Step 6: update the critic. The two simpler scores need it only for episodes
        # cut off by the time limit, but training it always means that runs with
        # different scores differ in nothing else.
        value_loss = update_value_net(
            value_net=value_net,
            value_optimizer=value_optimizer,
            states=states,
            returns=torch.cat(returns_per_episode),
            value_updates=training_config.value_updates,
        )

        # Step 7: discard the batch. The next pass collects new episodes, and only
        # these statistics are kept.
        episode_rewards.extend(episode.rewards.sum().item() for episode in episodes)
        episode_lengths.extend(len(episode.rewards) for episode in episodes)
        print(
            f"[Step {sum(episode_lengths):7d}]  episodes={len(episode_rewards):5d}  "
            f"avg25={np.mean(episode_rewards[-25:]):8.2f}  "
            f"policy_loss={policy_loss:8.2f}  value_loss={value_loss:9.2f}  "
            f"entropy={entropy:.3f}"
        )

    return episode_rewards, episode_lengths


@torch.no_grad()
def evaluate_policy(
    policy: PolicyNetwork, training_config: VPGTrainingConfig, device: torch.device
) -> float:
    """
    Run the evaluation episodes, always taking the most likely action.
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


# Title of the plot, name of the output files and name of the model for each score
RUN_NAMES: dict[ActionScore, tuple[str, str, str]] = {
    "advantage": ("Vanilla Policy Gradient", "vanilla_policy_gradient", "trained_vpg"),
    "reward_to_go": ("REINFORCE", "reinforce", "trained_reinforce"),
    "full_return": (
        "REINFORCE (Full Return)",
        "reinforce_full_return",
        "trained_reinforce_full_return",
    ),
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed", type=int, default=VPGTrainingConfig.seed)
    parser.add_argument(
        "--action-score",
        choices=get_args(ActionScore),
        default=VPGTrainingConfig.action_score,
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    settings = {} if arguments.action_score == "advantage" else REINFORCE_SETTINGS
    training_config = VPGTrainingConfig(
        seed=arguments.seed, action_score=arguments.action_score, **settings
    )

    # Initialize environment (discrete actions)
    env = gym.make("LunarLander-v3", continuous=False)
    n_actions = int(env.action_space.n)
    n_observations = env.observation_space.shape[0]
    print(f"Number of possible actions: {n_actions}")
    print(f"Number of state observations: {n_observations}")

    # PyTorch draws the initial weights and the actions
    torch.manual_seed(training_config.seed)

    # The environment draws its starting conditions. Later resets continue from it.
    env.reset(seed=training_config.seed)

    # With networks this small, moving data to a Mac's GPU (MPS) costs more time than the
    # GPU saves, so a Mac trains on its CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device: ", device)

    policy = PolicyNetwork(n_observations, n_actions).to(device)
    value_net = ValueNetwork(n_observations).to(device)

    policy_optimizer = optim.Adam(
        policy.parameters(), lr=training_config.policy_learning_rate
    )
    value_optimizer = optim.Adam(
        value_net.parameters(), lr=training_config.value_learning_rate
    )

    episode_rewards, episode_lengths = train_vpg(
        training_config=training_config,
        device=device,
        env=env,
        policy=policy,
        value_net=value_net,
        policy_optimizer=policy_optimizer,
        value_optimizer=value_optimizer,
    )
    env.close()

    evaluate_policy(policy, training_config, device)

    title, output_name, model_name = RUN_NAMES[training_config.action_score]
    plot_training_statistics(
        episode_rewards=episode_rewards,
        episode_lengths=episode_lengths,
        title=f"{title} Training Results",
        save_path=str(Path(__file__).with_name(f"{output_name}_training_results.png")),
        window=25,
        show=False,
    )

    # Only the actor is needed to act. The critic is a training aid.
    model_save_path = (
        REPOSITORY_FOLDER
        / "training_output_lunar_lander/discrete"
        / f"{output_name}_lunar_lander"
        / model_name
    )
    save_model_pytorch(policy, model_save_path)
    save_lunar_model_onnx(policy, model_save_path)


if __name__ == "__main__":
    main()
